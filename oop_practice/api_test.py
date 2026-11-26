import requests

url = "https://jsonplaceholder.typicode.com/users/1"

response = requests.delete(url)

print("Статус:", response.status_code)

if response.status_code == 200:
    print("Пользователь успешно удалён")
else:
    print("Ошибка удаления")
