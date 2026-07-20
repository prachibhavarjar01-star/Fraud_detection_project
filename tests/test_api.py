# ============================================================
# FASTAPI CLIENT TESTS
# ============================================================

import statistics
import time

import requests


API_URL = "http://127.0.0.1:8000"


SAMPLE_TRANSACTION = {
    "TransactionID": 123456,
    "TransactionAmt": 125.50,
    "ProductCD": "W",
    "card1": 12695,
    "card2": 490.0,
    "card3": 150.0,
    "card4": "visa",
    "card6": "debit",
    "P_emaildomain": "gmail.com",
    "R_emaildomain": None,
    "DeviceType": "desktop",
}


def print_test_result(
    test_name,
    passed,
    detail=""
):
    status = "PASS" if passed else "FAIL"

    print(
        f"[{status}] {test_name}"
    )

    if detail:
        print(
            f"       {detail}"
        )


def test_root():
    response = requests.get(
        f"{API_URL}/",
        timeout=30,
    )

    print_test_result(
        "Root endpoint",
        response.status_code == 200,
        f"status={response.status_code}",
    )


def test_health():
    response = requests.get(
        f"{API_URL}/health",
        timeout=30,
    )

    print_test_result(
        "Health endpoint",
        response.status_code == 200,
        f"response={response.json()}",
    )


def test_model_info():
    response = requests.get(
        f"{API_URL}/model-info",
        timeout=30,
    )

    print_test_result(
        "Model-info endpoint",
        response.status_code == 200,
        f"response={response.json()}",
    )


def test_valid_prediction():
    response = requests.post(
        f"{API_URL}/predict",
        params={
            "explain": True
        },
        json=SAMPLE_TRANSACTION,
        timeout=60,
    )

    passed = (
        response.status_code == 200
        and "fraud_probability"
        in response.json()
    )

    print_test_result(
        "Valid single prediction",
        passed,
        f"status={response.status_code}, "
        f"response={response.json()}",
    )


def test_negative_amount():
    invalid_transaction = (
        SAMPLE_TRANSACTION.copy()
    )

    invalid_transaction[
        "TransactionAmt"
    ] = -100

    response = requests.post(
        f"{API_URL}/predict",
        json=invalid_transaction,
        timeout=30,
    )

    print_test_result(
        "Negative amount rejected",
        response.status_code == 422,
        f"status={response.status_code}",
    )


def test_batch_prediction():
    transactions = []

    for index in range(10):
        transaction = (
            SAMPLE_TRANSACTION.copy()
        )

        transaction[
            "TransactionID"
        ] = 200000 + index

        transaction[
            "TransactionAmt"
        ] = 100.0 + index

        transactions.append(
            transaction
        )

    response = requests.post(
        f"{API_URL}/predict-batch",
        json={
            "transactions": transactions
        },
        timeout=120,
    )

    response_data = response.json()

    passed = (
        response.status_code == 200
        and response_data.get("count") == 10
    )

    print_test_result(
        "Batch of 10 transactions",
        passed,
        f"status={response.status_code}, "
        f"count={response_data.get('count')}",
    )


def test_large_batch_rejected():
    transactions = []

    for index in range(2000):
        transaction = (
            SAMPLE_TRANSACTION.copy()
        )

        transaction[
            "TransactionID"
        ] = 300000 + index

        transactions.append(
            transaction
        )

    response = requests.post(
        f"{API_URL}/predict-batch",
        json={
            "transactions": transactions
        },
        timeout=120,
    )

    # Pydantic list validation may return 422 before the
    # endpoint-level 400 check is reached.
    passed = response.status_code in {
        400,
        422,
    }

    print_test_result(
        "Batch of 2000 rejected",
        passed,
        f"status={response.status_code}",
    )


def test_latency(
    number_of_requests=20
):
    latencies = []

    for index in range(
        number_of_requests
    ):
        transaction = (
            SAMPLE_TRANSACTION.copy()
        )

        transaction[
            "TransactionID"
        ] = 400000 + index

        start = time.perf_counter()

        response = requests.post(
            f"{API_URL}/predict",
            params={
                "explain": False
            },
            json=transaction,
            timeout=60,
        )

        elapsed_ms = (
            time.perf_counter() - start
        ) * 1000

        if response.status_code == 200:
            latencies.append(
                elapsed_ms
            )

    if not latencies:
        print_test_result(
            "Latency benchmark",
            False,
            "No successful requests.",
        )
        return

    sorted_latencies = sorted(
        latencies
    )

    p95_index = min(
        int(
            0.95
            * len(sorted_latencies)
        ),
        len(sorted_latencies) - 1,
    )

    mean_latency = statistics.mean(
        latencies
    )

    median_latency = statistics.median(
        latencies
    )

    p95_latency = sorted_latencies[
        p95_index
    ]

    print_test_result(
        "Latency benchmark",
        True,
        (
            f"mean={mean_latency:.2f} ms, "
            f"median={median_latency:.2f} ms, "
            f"P95={p95_latency:.2f} ms"
        ),
    )


def run_all_tests():
    print(
        "=" * 70
    )

    print(
        "FRAUD DETECTION API TESTS"
    )

    print(
        "=" * 70
    )

    test_root()
    test_health()
    test_model_info()
    test_valid_prediction()
    test_negative_amount()
    test_batch_prediction()
    test_large_batch_rejected()
    test_latency()

    print(
        "=" * 70
    )


if __name__ == "__main__":
    try:
        run_all_tests()

    except requests.ConnectionError:
        print(
            "[FAIL] Could not connect to FastAPI."
        )

        print(
            "Start it first using:"
        )

        print(
            "uvicorn src.api.main:app --reload"
        ) 