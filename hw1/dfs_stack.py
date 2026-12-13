import csv
edgeFile = 'edges.csv'


def dfs(start, end):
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
        
    stack = [(start, [start], 0)]  # (node, path, total_distance)
    visited = set()
    num_visited = 0

    while stack:
        node, path, dist = stack.pop()
        if node in visited:
            continue
        visited.add(node)
        num_visited += 1

        if node == end:
            return path, round(dist, 3), num_visited-1
        
        for neighbor in graph.get(node, []):
            if neighbor not in visited:
                stack.append((neighbor, path + [neighbor], dist + distance[(node, neighbor)]))

    return [], 0, num_visited  # no answer

if __name__ == '__main__':
    path, dist, num_visited = dfs(2270143902, 1079387396)
    print(f'The number of path nodes: {len(path)}')
    print(f'Total distance of path: {dist}')
    print(f'The number of visited nodes: {num_visited}')
