"""Cubical superlevel topology and ambient winding in two spatial dimensions."""

import numpy as np


def _lower_pair(values, periodic, axis):
    if periodic:
        return np.minimum(values, np.roll(values, -1, axis=axis))
    if axis == 0:
        return np.minimum(values[:-1], values[1:])
    return np.minimum(values[:, :-1], values[:, 1:])


def _cell_counts(values, periodic, thresholds):
    x_edges = _lower_pair(values, periodic[0], axis=0)
    y_edges = _lower_pair(values, periodic[1], axis=1)
    faces = _lower_pair(x_edges, periodic[1], axis=1)

    def counts(cells):
        finite = np.sort(cells[np.isfinite(cells)])
        return len(finite) - np.searchsorted(finite, thresholds, side="left")

    num_vertices = counts(values)
    return num_vertices, num_vertices - counts(x_edges) - counts(y_edges) + counts(faces)


def excursion_topology(field, thresholds, periodic=(True, True), mask=None,
                       winding=False, persistence=False, twist=None):
    """Return Betti numbers in the order of the given superlevel thresholds.

    Data samples are vertices. An edge or square enters when all its vertices
    are active. A masked point is never active. Winding, when requested,
    measures the image in the ambient two-axis periodic lattice. A twist
    gives the two winding parities on which an exchange sign is reversed.
    """
    values = np.asarray(field, dtype=float)
    thresholds = np.asarray(thresholds, dtype=float)
    if values.ndim != 2 or min(values.shape) < 3:
        raise ValueError("the field must be a two-axis grid with at least three samples per axis")
    if thresholds.ndim != 1 or np.any(np.isnan(thresholds)):
        raise ValueError("thresholds must be a one-dimensional array without NaN")
    if twist is not None:
        if len(twist) != 2 or any(axis and not wrap for axis, wrap in zip(twist, periodic)):
            raise ValueError("a twist can only select periodic axes")
        winding = True
    if mask is None:
        keep = np.ones(values.shape, dtype=bool)
    else:
        keep = np.asarray(mask, dtype=bool)
        if keep.shape != values.shape:
            raise ValueError("the mask must have the same shape as the field")
    if not np.all(np.isfinite(values[keep])):
        raise ValueError("values at retained vertices must be finite")
    effective = np.where(keep, values, -np.inf)
    counts, euler = _cell_counts(effective, periodic, thresholds)
    nx, ny = values.shape
    number_vertices = nx * ny
    beta2 = np.where((counts == number_vertices) & all(periodic), 1, 0)
    values_flat = effective.ravel()
    vertices = np.flatnonzero(keep).tolist()
    vertex_values = values_flat.tolist()
    vertices.sort(key=vertex_values.__getitem__, reverse=True)

    parent = [-1] * number_vertices
    weight = [1] * number_vertices
    birth = [0.] * number_vertices if persistence else None
    finite_bars = []
    roots = 0
    if twist is not None:
        frustrated = [False] * number_vertices
        frustrated_size = 0
    if winding:
        offset_x = [0] * number_vertices
        offset_y = [0] * number_vertices
        independent_first = None
        rank = 0
        wraps_x = False
        wraps_y = False

    def root_unweighted(vertex):
        while parent[vertex] != vertex:
            parent[vertex] = parent[parent[vertex]]
            vertex = parent[vertex]
        return vertex

    def root_weighted(vertex):
        displacement_x = displacement_y = 0
        while parent[vertex] != vertex:
            old_parent = parent[vertex]
            grandparent = parent[old_parent]
            if old_parent != grandparent:
                parent[vertex] = grandparent
                offset_x[vertex] += offset_x[old_parent]
                offset_y[vertex] += offset_y[old_parent]
            displacement_x += offset_x[vertex]
            displacement_y += offset_y[vertex]
            vertex = parent[vertex]
        return vertex, displacement_x, displacement_y

    def connect(new_vertex, neighbor, step_x, step_y):
        nonlocal roots, wraps_x, wraps_y, rank, independent_first, frustrated_size
        if parent[neighbor] == -1:
            return
        if winding:
            root_a, ax, ay = root_weighted(new_vertex)
            root_b, bx, by = root_weighted(neighbor)
            shift_x, shift_y = step_x + ax - bx, step_y + ay - by
        else:
            root_a, root_b = root_unweighted(new_vertex), root_unweighted(neighbor)
        if root_a == root_b:
            if winding and (shift_x or shift_y):
                wraps_x = wraps_x or bool(shift_x)
                wraps_y = wraps_y or bool(shift_y)
                if rank == 0:
                    independent_first = (shift_x, shift_y)
                    rank = 1
                elif rank == 1 and independent_first[0] * shift_y != independent_first[1] * shift_x:
                    rank = 2
                if twist is not None and not frustrated[root_a]:
                    odd = (twist[0] * (shift_x // nx) + twist[1] * (shift_y // ny)) % 2
                    if odd:
                        frustrated[root_a] = True
                        frustrated_size += weight[root_a]
            return
        if weight[root_a] < weight[root_b]:
            root_a, root_b = root_b, root_a
            if winding:
                shift_x, shift_y = -shift_x, -shift_y
        parent[root_b] = root_a
        if twist is not None:
            if frustrated[root_a] != frustrated[root_b]:
                frustrated_size += weight[root_b] if frustrated[root_a] else weight[root_a]
            frustrated[root_a] = frustrated[root_a] or frustrated[root_b]
        weight[root_a] += weight[root_b]
        if winding:
            offset_x[root_b], offset_y[root_b] = shift_x, shift_y
        if persistence:
            death = vertex_values[new_vertex]
            older = max(birth[root_a], birth[root_b])
            younger = min(birth[root_a], birth[root_b])
            if younger > death:
                finite_bars.append((younger, death))
            birth[root_a] = older
        roots -= 1

    def activate(vertex):
        nonlocal roots
        parent[vertex] = vertex
        roots += 1
        if persistence:
            birth[vertex] = vertex_values[vertex]
        i, j = divmod(vertex, ny)
        if i > 0:
            connect(vertex, vertex - ny, -1, 0)
        elif periodic[0]:
            connect(vertex, vertex + (nx - 1) * ny, -1, 0)
        if i < nx - 1:
            connect(vertex, vertex + ny, 1, 0)
        elif periodic[0]:
            connect(vertex, vertex - (nx - 1) * ny, 1, 0)
        if j > 0:
            connect(vertex, vertex - 1, 0, -1)
        elif periodic[1]:
            connect(vertex, vertex + ny - 1, 0, -1)
        if j < ny - 1:
            connect(vertex, vertex + 1, 0, 1)
        elif periodic[1]:
            connect(vertex, vertex - ny + 1, 0, 1)

    beta0 = [0] * len(thresholds)
    ranks, x_present, y_present = beta0.copy(), beta0.copy(), beta0.copy()
    compatible = [None] * len(thresholds)
    inserted = 0
    for index in np.argsort(thresholds)[::-1]:
        level = thresholds[index]
        while inserted < len(vertices) and vertex_values[vertices[inserted]] >= level:
            activate(vertices[inserted])
            inserted += 1
        beta0[index] = roots
        if winding:
            ranks[index], x_present[index], y_present[index] = rank, wraps_x, wraps_y
        if twist is not None and inserted:
            compatible[index] = (inserted - frustrated_size) / inserted

    beta1 = np.asarray(beta0, dtype=int) + beta2 - euler
    retained = len(vertices)
    result = {
        "thresholds": thresholds.tolist(),
        "areas": (counts / retained).tolist() if retained else np.zeros(len(counts)).tolist(),
        "euler": euler.tolist(),
        "beta0": beta0,
        "beta1": beta1.tolist(),
        "beta2": beta2.tolist(),
    }
    if winding:
        if any(r > b for r, b in zip(ranks, beta1)):
            raise RuntimeError("ambient winding exceeds first Betti number")
        result.update(winding_rank=ranks, wraps_x=x_present, wraps_y=y_present)
    if twist is not None:
        result.update(compatible_fraction=compatible)
    if persistence:
        for vertex in vertices[inserted:]:
            activate(vertex)
        result.update(
            finite_h0_bars=finite_bars,
            essential_h0_births=[birth[vertex] for vertex in vertices if parent[vertex] == vertex],
        )
    return result


def torus_h1_bars(field):
    """Finite superlevel H1 bars via the dual graph of the complementary faces.

    The input is an unmasked doubly periodic vertex array. The infinite
    winding classes are excluded. Each returned pair is (birth, death) in
    descending field units.
    """
    field = np.asarray(field, dtype=float)
    if field.ndim != 2 or min(field.shape) < 3 or not np.all(np.isfinite(field)):
        raise ValueError("the dual filtration requires a finite unmasked torus grid")
    nx, ny = field.shape
    x_edges = _lower_pair(field, True, 0)
    y_edges = _lower_pair(field, True, 1)
    faces = _lower_pair(x_edges, True, 1)
    # Event 0 is a dual vertex (primal face); event 1 is a dual edge.
    events = [(value, 0, i, i) for i, value in enumerate(faces.ravel())]
    for i in range(nx):
        for j in range(ny):
            here = i * ny + j
            events.append((x_edges[i, j], 1, here, i * ny + (j - 1) % ny))
            events.append((y_edges[i, j], 1, here, ((i - 1) % nx) * ny + j))
    events.sort()
    parent = list(range(field.size))
    weight = [1] * field.size
    births = faces.ravel().tolist()

    def root(site):
        while parent[site] != site:
            parent[site] = parent[parent[site]]
            site = parent[site]
        return site

    bars = []
    for level, edge, a, b in events:
        if not edge:
            continue
        x, y = root(a), root(b)
        if x == y:
            continue
        if weight[x] < weight[y]:
            x, y = y, x
        parent[y] = x
        weight[x] += weight[y]
        younger = max(births[x], births[y])
        births[x] = min(births[x], births[y])
        if level > younger:
            bars.append((float(level), float(younger)))
    return bars
