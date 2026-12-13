import csv
edgeFile = 'edges.csv'
heuristicFile = 'heuristic_values.csv'


def astar(start, end):
    graph = {}  # neighbor
    distance = {}

    with open(edgeFile, newline='') as csvfile:
        reader = csv.reader(csvfile)
        next(reader)  # skip first line
        for road in reader:
            s, e, dist = int(road[0]), int(road[1]), float(road[2])  
            if s not in graph:
                graph[s] = []
            graph[s].append(e)
            distance[(s, e)] = dist

    heuristic = {}
    with open(heuristicFile, newline='') as csvfile:
        reader = csv.reader(csvfile)
        headers = next(reader)  # store first line
        for row in reader:
            node = int(row[0])
            heuristic[node] = {}
            for i in range(1, len(row)):
                heuristic[node][int(headers[i])] = float(row[i])  # store all heuristic value

    def h(n):  # h(n)
        return heuristic.get(n, {}).get(end)  # no node, return empty

    open_list = [(start, 0)]  # (node, g(n))
    through = {start: None}  # route
    cost_so_far = {start: 0}  # g(n) to each node
    num_visited = 0

    while open_list:
        current_node, g_cost = min(open_list, key=lambda x: x[1] + h(x[0]))  # find least f(n) node  f(n): g(n) + h(n)
        open_list.remove((current_node, g_cost))
        num_visited += 1

        if current_node == end:
            path = []
            while current_node is not None:
                path.append(current_node)
                current_node = through.get(current_node)
            return path, round(cost_so_far[end], 3), num_visited-1

        for neighbor in graph.get(current_node, []):
            new_cost = cost_so_far[current_node] + distance[(current_node, neighbor)]
            if neighbor not in cost_so_far or new_cost < cost_so_far[neighbor]:
                cost_so_far[neighbor] = new_cost
                open_list.append((neighbor, new_cost))
                through[neighbor] = current_node

    return [], 0, num_visited

if __name__ == '__main__':
    path, dist, num_visited = astar(1718165260, 8513026827)
    print(f'The number of path nodes: {len(path)}')
    print(f'Total distance of path: {dist}')
    print(f'The number of visited nodes: {num_visited}')