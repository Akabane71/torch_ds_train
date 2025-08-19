import os
import ssl

print("当前 MASTER_ADDR:", os.environ.get("MASTER_ADDR"))

import socket

server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
server.bind(('0.0.0.0', 29505))  # 监听所有本地IP的2500端口
server.listen(5)
print("Listening on port 29505...")

while True:
    conn, addr = server.accept()
    print(f"Connected by {addr}")
    conn.sendall(b"Hello from server!")
    conn.close()
