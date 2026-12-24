import cv2
import numpy as np
import networkx as nx
from collections import Counter
from pathlib import Path

from skimage.morphology import skeletonize
from config import ENDPOINT_DIR_RADIUS, SKELETON_MIN_PIXELS, ATTACH_DIST, GAP_DMAX, GAP_BETA

GAP_CAP = GAP_DMAX + GAP_BETA * np.pi + 1.0


def skeleton_components(wire_mask):
    binary = wire_mask > 0
    sk = skeletonize(binary)
    num_labels, labels = cv2.connectedComponents(sk.astype(np.uint8), connectivity=8)
    component_sizes = np.bincount(
        labels.ravel(),
        minlength=num_labels
    )
    component_sizes = component_sizes[1:]

    return sk, labels, component_sizes


def get_boxes(symbols):
    boxes = {}

    for index, symbol in enumerate(symbols):
        if hasattr(symbol, "bbox"):
            boxes[symbol.id] = tuple(int(v) for v in symbol.bbox)
        else:
            boxes[index] = tuple(int(v) for v in symbol)

    return boxes


def find_endpoints(sk, labels):
    kernel = np.ones((3, 3), dtype=np.float32)
    sk_float = sk.astype(np.float32)
    neighbours = cv2.filter2D(sk_float, -1, kernel, borderType=cv2.BORDER_CONSTANT) - sk_float
    ys, xs = np.nonzero((sk_float == 1) & (neighbours == 1))
    endpoints = []
    component_pixels = {}

    for x, y in zip(xs, ys):
        component_id = int(labels[y, x])
        if component_id == 0:
            continue

        if component_id not in component_pixels:
            yy, xx = np.nonzero(labels == component_id)
            component_pixels[component_id] = (xx, yy)

        xx, yy = component_pixels[component_id]
        distances = np.hypot(xx - x, yy - y)
        near = (distances > 0) & (distances <= ENDPOINT_DIR_RADIUS)

        if not np.any(near):
            continue

        direction = np.array([x - xx[near].mean(), y - yy[near].mean()], dtype=np.float32)
        norm = np.linalg.norm(direction)
        if norm < 1e-9:
            continue

        direction /= norm
        endpoints.append({
            "x": int(x),
            "y": int(y),
            "dx": float(direction[0]),
            "dy": float(direction[1]),
            "comp": component_id,
            "touches_symbol": False
        })

    return endpoints


def attach_symbols(labels, boxes):
    height, width = labels.shape
    pieces = []
    contacts = {symbol_id: [] for symbol_id in boxes}
    junk_removed = 0

    for piece in range(1, int(labels.max()) + 1):
        piece_mask = (labels == piece).astype(np.uint8)
        touched = []

        if cv2.countNonZero(piece_mask) >= SKELETON_MIN_PIXELS:
            for symbol_id, (x, y, w, h) in boxes.items():
                x1 = max(0, x - ATTACH_DIST)
                y1 = max(0, y - ATTACH_DIST)
                x2 = min(width, x + w + ATTACH_DIST)
                y2 = min(height, y + h + ATTACH_DIST)

                if x2 <= x1 or y2 <= y1:
                    continue

                count, _, _, centroids = cv2.connectedComponentsWithStats(
                    piece_mask[y1:y2, x1:x2],
                    connectivity=8
                )

                for k in range(1, count):
                    touched.append((symbol_id, centroids[k][0] + x1, centroids[k][1] + y1))

        if not touched:
            junk_removed += 1
            continue

        pieces.append(piece)
        for symbol_id, cx, cy in touched:
            contacts[symbol_id].append((float(cx), float(cy), piece))

    return pieces, contacts, junk_removed


def mark_free_ends(ends, boxes):
    for end in ends:
        end["touches_symbol"] = any(
            x - ATTACH_DIST <= end["x"] < x + w + ATTACH_DIST
            and y - ATTACH_DIST <= end["y"] < y + h + ATTACH_DIST
            for x, y, w, h in boxes.values()
        )

    return ends


def angle_between(a, b):
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)

    if norm_a == 0 or norm_b == 0:
        return np.pi

    cosine = np.dot(a, b) / (norm_a * norm_b)
    cosine = np.clip(cosine, -1.0, 1.0)

    return float(np.arccos(cosine))


def gap_cost(a, b):
    if a["touches_symbol"] or b["touches_symbol"]:
        return None

    if a["comp"] == b["comp"]:
        return None

    pa = np.array([a["x"], a["y"]], dtype=float)
    pb = np.array([b["x"], b["y"]], dtype=float)
    distance = float(np.linalg.norm(pb - pa))

    if distance > GAP_DMAX:
        return None

    angle_a = angle_between(np.array([a["dx"], a["dy"]], dtype=float), pb - pa)
    angle_b = angle_between(np.array([b["dx"], b["dy"]], dtype=float), pa - pb)

    return distance + GAP_BETA * (angle_a + angle_b) / 2.0


def match_gaps(ends):
    graph = nx.Graph()

    for i in range(len(ends)):
        for j in range(i + 1, len(ends)):
            cost = gap_cost(ends[i], ends[j])
            if cost is not None:
                graph.add_edge(i, j, weight=GAP_CAP - cost)

    matching = nx.max_weight_matching(graph, maxcardinality=False)

    return sorted(tuple(sorted(pair)) for pair in matching)


def find_root(parent, piece):
    while parent[piece] != piece:
        parent[piece] = parent[parent[piece]]
        piece = parent[piece]

    return piece


def union_pieces(parent, a, b):
    root_a = find_root(parent, a)
    root_b = find_root(parent, b)

    if root_a != root_b:
        parent[root_b] = root_a


def build_topology(wire_mask, symbols, repair=True):
    boxes = get_boxes(symbols)
    sk, labels, _ = skeleton_components(wire_mask)
    pieces, piece_contacts, junk_removed = attach_symbols(labels, boxes)

    ends = [end for end in find_endpoints(sk, labels) if end["comp"] in pieces]
    mark_free_ends(ends, boxes)

    parent = {piece: piece for piece in pieces}
    pairs = match_gaps(ends) if repair else []

    for i, j in pairs:
        union_pieces(parent, ends[i]["comp"], ends[j]["comp"])

    groups = {}
    for piece in pieces:
        groups.setdefault(find_root(parent, piece), []).append(piece)

    ordered_groups = sorted(groups.values(), key=min)
    nets = {net_id: sorted(group) for net_id, group in enumerate(ordered_groups)}
    piece_to_net = {piece: net_id for net_id, group in nets.items() for piece in group}

    contacts = {}
    for symbol_id, items in piece_contacts.items():
        x, y, w, h = boxes[symbol_id]
        axis = 0 if w >= h else 1
        items = sorted(items, key=lambda item: (item[axis], item[1 - axis]))
        contacts[symbol_id] = [piece_to_net[piece] for _, _, piece in items]

    facts = []
    for symbol_id, net_ids in contacts.items():
        for net_id, count in Counter(net_ids).items():
            if count > 1:
                facts.append({
                    "type": "short_circuit",
                    "symbol": symbol_id,
                    "net": net_id,
                    "contact_count": count
                })

    stats = {
        "junk_removed": junk_removed,
        "nets_before_repair": len(pieces),
        "nets_after_repair": len(nets),
        "gaps_repaired": len(pairs),
        "false_nodes_removed": len(pieces) - len(nets)
    }

    topology = {
        "nets": nets,
        "contacts": contacts,
        "facts": facts,
        "labels": labels,
        "ends": ends,
        "gap_pairs": pairs
    }

    return topology, stats


def apply_labels(topology, labels, values=None):
    nets = topology["nets"]
    contacts = topology["contacts"]
    values = values or {}

    ground_nets = set()
    for symbol_id, class_name in labels.items():
        if class_name == "ground":
            ground_nets.update(contacts.get(symbol_id, []))

    net_to_node = {}
    next_node = 1

    for net_id in sorted(nets):
        if net_id in ground_nets:
            net_to_node[net_id] = 0
        else:
            net_to_node[net_id] = next_node
            next_node += 1

    components = []
    facts = {
        "shorted": [],
        "floating_nets": [],
        "bad_terminal_count": []
    }
    node_terminal_count = {}

    for symbol_id in sorted(labels):
        class_name = labels[symbol_id]
        terminals = [
            net_to_node[net_id]
            for net_id in contacts.get(symbol_id, [])
            if net_id in net_to_node
        ]

        components.append({
            "symbol_id": symbol_id,
            "type": class_name,
            "terminals": terminals,
            "value": values.get(symbol_id)
        })

        if class_name == "ground":
            if len(set(terminals)) != 1:
                facts["bad_terminal_count"].append({
                    "symbol_id": symbol_id,
                    "terminal_count": len(set(terminals))
                })
            continue

        for node in terminals:
            node_terminal_count[node] = node_terminal_count.get(node, 0) + 1

        if len(terminals) == 2 and terminals[0] == terminals[1]:
            facts["shorted"].append(symbol_id)

        if len(terminals) != 2:
            facts["bad_terminal_count"].append({
                "symbol_id": symbol_id,
                "terminal_count": len(terminals)
            })

    facts["floating_nets"] = [
        node
        for node, count in sorted(node_terminal_count.items())
        if node != 0 and count == 1
    ]

    return {
        "nodes": sorted(set(net_to_node.values())),
        "components": components,
        "facts": facts
    }


def draw_debug(topology, image, path):
    output = image.copy()
    if output.ndim == 2:
        output = cv2.cvtColor(output, cv2.COLOR_GRAY2BGR)

    rng = np.random.default_rng(42)
    kernel = np.ones((3, 3), dtype=np.uint8)

    for net_id in sorted(topology["nets"]):
        color = tuple(int(v) for v in rng.integers(50, 256, size=3))
        for piece_id in topology["nets"][net_id]:
            mask = cv2.dilate((topology["labels"] == piece_id).astype(np.uint8), kernel) > 0
            output[mask] = color

    ends = topology["ends"]
    for i, j in topology["gap_pairs"]:
        a = ends[i]
        b = ends[j]
        cv2.line(output, (a["x"], a["y"]), (b["x"], b["y"]), (0, 255, 255), 2)

    for end in ends:
        if not end["touches_symbol"]:
            cv2.circle(output, (end["x"], end["y"]), 3, (0, 0, 255), -1)

    success, buffer = cv2.imencode(Path(path).suffix or ".png", output)
    if not success:
        raise IOError(f"Could not encode debug image: {path}")

    buffer.tofile(str(path))

    return output