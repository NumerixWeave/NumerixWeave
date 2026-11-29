from taichi.lang.impl import get_runtime


def get_snode_structure_and_count():
    program = get_runtime().prog
    num_roots = program.get_snode_tree_size()
    snode_structure = []
    max_depth = 0
    total_snodes = 0

    def visit(node, depth, path):
        nonlocal max_depth, total_snodes
        max_depth = max(max_depth, depth)
        total_snodes += 1
        node_info = (depth, node, path)
        snode_structure.append(node_info)

        num_children = node.get_num_ch()
        for i in range(num_children):
            child = node.get_ch(i)
            child_path = [*path, i]
            visit(child, depth + 1, child_path)

    for i in range(num_roots):
        root = program.get_snode_root(i)
        visit(root, 0, [i])

    print("Maximum depth:", max_depth)
    print("Total number of SNodes:", total_snodes)

    return snode_structure, max_depth, total_snodes
