"""
Ayvia Worker — программа для участника с мощным ПК.

Подключает видеокарту/процессор и ВЫПОЛНЯЕТ реальную работу, за которую
начисляются кредиты в блокчейне ayvia-chain. Вход БЕЗ взноса — ты
зарабатываешь за труд, а не платишь за вход.

Каркас: в do_one_unit_of_work() подставляется настоящая задача (обслуживание
запросов к локальной модели, шаг дообучения, проверка/очистка данных).

Запуск:  python worker.py --worker-id <твой_id> --mode inference
         (--chain http://адрес_сервера:8167 — если блокчейн на другом хосте)
"""
from __future__ import annotations
import argparse
import time
import httpx


def do_one_unit_of_work(mode: str) -> float:
    """Заглушка объёма работы. В реальной версии возвращает ИЗМЕРЕННЫЙ объём."""
    time.sleep(1)
    return 1.0


def run(chain: str, worker_id: str, mode: str) -> None:
    print(f"Ayvia worker запущен. Участник: {worker_id}, режим: {mode}")
    print("Вход без взноса. Начисление — строго за реально выполненную работу.")
    with httpx.Client(base_url=chain, timeout=30) as client:
        while True:
            units = do_one_unit_of_work(mode)
            try:
                r = client.post("/work", json={
                    "worker_id": worker_id, "work_type": mode,
                    "units": units, "detail": f"{mode} batch"})
                data = r.json()
                print(f"+{data.get('credits_awarded', 0)} кредитов | "
                      f"баланс: {data.get('balance', 0)}")
            except Exception as e:
                print(f"блокчейн недоступен ({e}), повтор через 10с")
                time.sleep(10)
            time.sleep(5)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--chain", default="http://localhost:8167",
                   help="адрес блокчейн-сервиса ayvia-chain")
    p.add_argument("--worker-id", required=True)
    p.add_argument("--mode", default="inference",
                   choices=["inference", "training", "validation"])
    args = p.parse_args()
    run(args.chain, args.worker_id, args.mode)
