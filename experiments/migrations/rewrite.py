"""Scope-aware SQL rewrites that move reference SQL onto a migrated schema."""

from sqlglot import exp
from sqlglot.optimizer.scope import traverse_scope

from repair_sql import UnsupportedSQL, parse, resolve


def render(tree):
    return tree.sql(dialect="sqlite")


def base_tables(sql):
    names = set()
    for scope in traverse_scope(parse(sql)):
        for _, source in scope.selected_sources.values():
            if isinstance(source, exp.Table):
                names.add(source.name.casefold())
    return names


def expand_stars(sql, columns):
    """Spell out * and alias.* below the outermost query; columns maps a casefolded table
    name to its column names in order. The outermost projection keeps its *."""
    tree = parse(sql)
    for scope in traverse_scope(tree):
        if scope.is_root or not isinstance(scope.expression, exp.Select):
            continue
        sources = {alias.casefold(): (alias, source)
                   for alias, (_, source) in scope.selected_sources.items()}
        projections, changed = [], False
        for node in scope.expression.expressions:
            if isinstance(node, exp.Star):
                aliases = list(sources)
            elif isinstance(node, exp.Column) and isinstance(node.this, exp.Star):
                aliases = [node.table.casefold()]
            else:
                projections.append(node)
                continue
            for key in aliases:
                if key not in sources:
                    raise UnsupportedSQL(f"Unknown source {key}.*")
                alias, source = sources[key]
                if isinstance(source, exp.Table):
                    if source.name.casefold() not in columns:
                        raise UnsupportedSQL(f"Unknown table {source.name}")
                    names = columns[source.name.casefold()]
                else:
                    names = source.expression.named_selects
                projections += [exp.column(name, table=alias, quoted=True) for name in names]
            changed = True
        if changed:
            scope.expression.set("expressions", projections)
    return render(tree)


def _check_using(tree, column):
    for join in tree.find_all(exp.Join):
        if any(ident.name.casefold() == column for ident in join.args.get("using") or []):
            raise UnsupportedSQL("JOIN USING on the target column")


def column_refs(tree, table, column, schema):
    """(scope, node) pairs bound to table.column. Ambiguous references raise."""
    _check_using(tree, column)
    found, seen = [], set()
    for scope in traverse_scope(tree):
        for node in scope.columns:
            if node.name.casefold() != column or id(node) in seen:
                continue
            seen.add(id(node))
            alias, source = resolve(scope, node, schema)
            if alias is None:
                raise UnsupportedSQL(f"Unresolved reference to {column}")
            if source is not None and source.name.casefold() == table:
                found.append((scope, node))
    return found


def _replace(scope, node, replacement):
    """Replace a reference, keeping the output name of derived projections."""
    projected = (node.parent is scope.expression and node.arg_key == "expressions"
                 and not scope.is_root)
    node.replace(exp.alias_(replacement, node.name) if projected else replacement)


def rename_column(sql, table, column, new, schema):
    tree = parse(sql)
    for scope, node in column_refs(tree, table, column, schema):
        renamed = node.copy()
        renamed.set("this", exp.to_identifier(new))
        _replace(scope, node, renamed)
    return render(tree)


def rename_table(sql, table, new):
    tree = parse(sql)
    for scope in traverse_scope(tree):
        for _, source in scope.selected_sources.values():
            if isinstance(source, exp.Table) and source.name.casefold() == table:
                if not source.alias:
                    source.set("alias", exp.TableAlias(this=exp.to_identifier(source.name)))
                source.set("this", exp.to_identifier(new))
    return render(tree)


def replace_source(sql, table, query):
    """Read the derived table `query` wherever table is read, under the same name."""
    tree = parse(sql)
    for scope in traverse_scope(tree):
        for _, source in scope.selected_sources.values():
            if isinstance(source, exp.Table) and source.name.casefold() == table:
                alias = source.args.get("alias")
                alias = alias.copy() if alias else exp.TableAlias(this=source.this.copy())
                source.replace(exp.Subquery(this=parse(query), alias=alias))
    return render(tree)


def lookup_column(sql, table, column, build, schema):
    """Replace each bound reference with build(alias), alias naming its row in scope."""
    tree = parse(sql)
    for scope, node in column_refs(tree, table, column, schema):
        alias, _ = resolve(scope, node, schema)
        _replace(scope, node, build(alias))
    return render(tree)


def substitute_column(sql, table, column, build, schema):
    """Replace each bound reference with build(reference), a decoding expression."""
    tree = parse(sql)
    for scope, node in column_refs(tree, table, column, schema):
        _replace(scope, node, exp.Paren(this=build(node.copy())))
    return render(tree)


def _comparison(node):
    subject = node
    while isinstance(subject.parent, (exp.Paren, exp.Lower, exp.Upper, exp.Collate, exp.Trim)):
        subject = subject.parent
    pred = subject.parent
    if isinstance(pred, (exp.EQ, exp.NEQ)):
        return [pred.expression if pred.this is subject else pred.this]
    if isinstance(pred, exp.In) and pred.this is subject and not pred.args.get("query"):
        return list(pred.expressions)
    return None


def replace_literals(sql, table, column, codes, schema):
    """Recode string literals compared with table.column. Other uses raise."""
    tree = parse(sql)
    refs = column_refs(tree, table, column, schema)
    folded = {label.casefold(): code for label, code in codes.items()}
    if len(folded) != len(codes):
        raise UnsupportedSQL("Case-folded labels collide")
    for _, node in refs:
        peers = _comparison(node)
        if not peers:
            raise UnsupportedSQL("Target column used outside an equality predicate")
        for peer in peers:
            if not (isinstance(peer, exp.Literal) and peer.is_string
                    and peer.this.casefold() in folded):
                raise UnsupportedSQL("Comparison against a non-domain value")
            peer.set("this", folded[peer.this.casefold()])
    return render(tree)


def soft_delete_filter(sql, table, flag):
    """Exclude tombstoned rows wherever the table is read."""
    tree = parse(sql)
    for scope in traverse_scope(tree):
        for _, source in scope.selected_sources.values():
            if not (isinstance(source, exp.Table) and source.name.casefold() == table):
                continue
            predicate = exp.column(flag, source.alias_or_name).eq(exp.Literal.number(0))
            parent = source.parent
            if isinstance(parent, exp.Join) and parent.args.get("side"):
                on = parent.args.get("on")
                if on is None:
                    raise UnsupportedSQL("Outer join without ON")
                parent.set("on", exp.and_(on, predicate))
            elif isinstance(scope.expression, exp.Select):
                scope.expression.where(predicate, copy=False)
            else:
                raise UnsupportedSQL("Target read outside a SELECT")
    return render(tree)
