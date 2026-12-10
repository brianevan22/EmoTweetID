import time, statistics, requests
u = "https://emotweetid-default-rtdb.asia-southeast1.firebasedatabase.app/ringkasan.json"
ms = []
for _ in range(5):
    t = time.perf_counter(); r = requests.get(u)
    ms.append((time.perf_counter() - t) * 1000)
print(r.status_code, [round(x) for x in ms], "median", round(statistics.median(ms)), "ms;", len(r.content), "byte")