import json
import os

USER_FILE = "users.json"


def load_users():
    if not os.path.exists(USER_FILE):
        return {}

    try:
        with open(USER_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def save_users(users):
    with open(USER_FILE, "w", encoding="utf-8") as f:
        json.dump(users, f, indent=4)


def login(username, password):
    users = load_users()

    if username in users and users[username]["password"] == password:
        return True, users[username]["role"]

    return False, None


def signup(username, password, role):
    users = load_users()

    if username in users:
        return False

    users[username] = {
        "password": password,
        "role": role
    }
    save_users(users)
    return True