import socket
import ssl
import pprint

# Параметры подключения
hostname = 'www.google.com'
port = 443

# 1. Создание TCP-сокета
sock = socket.create_connection((hostname, port))
print(f"[+] TCP-соединение установлено с {hostname}:{port}")

# 2. Создание SSL-контекста
context = ssl.create_default_context()
# context.check_hostname = True  # Включена по умолчанию
# context.verify_mode = ssl.CERT_REQUIRED

# 3. Оборачивание TCP-сокета в TLS-соединение
ssl_sock = context.wrap_socket(sock, server_hostname=hostname)
print("[+] TLS-соединение установлено.")

# 4. Получение информации о сертификате
cert = ssl_sock.getpeercert()
print("[+] Сертификат получен:")
pprint.pprint(cert)

# 5. Отправка HTTP-запроса
request = f"GET / HTTP/1.1\r\nHost: {hostname}\r\nConnection: close\r\n\r\n"
ssl_sock.send(request.encode())

# 6. Получение ответа
response = b""
while True:
    data = ssl_sock.recv(4096)
    if not data:
        break
    response += data

# 7. Закрытие соединения
ssl_sock.close()
print("[+] TLS-соединение закрыто.\n")

# 8. Вывод содержимого ответа
print("Ответ от сервера:")
print(response.decode(errors='ignore'))
