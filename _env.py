"""Загружает переменные из файла .env (если установлен python-dotenv).
Импортируется первым в точках входа, чтобы os.getenv(...) видел настройки."""
try:
    from dotenv import load_dotenv
    load_dotenv()
except Exception:
    pass
