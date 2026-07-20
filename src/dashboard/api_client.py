import requests


def _handle_response(response: requests.Response) -> dict:
    """
    Validate an HTTP response and return JSON.
    """

    try:
        response.raise_for_status()
        return response.json()

    except requests.exceptions.HTTPError as exc:
        try:
            detail = response.json()
        except ValueError:
            detail = response.text

        raise RuntimeError(
            f"FastAPI returned status {response.status_code}: {detail}"
        ) from exc


def call_health(api_url: str) -> dict:
    """
    Check whether the FastAPI service is running.
    """

    try:
        response = requests.get(
            f"{api_url}/health",
            timeout=10
        )

        return _handle_response(response)

    except requests.exceptions.ConnectionError as exc:
        raise RuntimeError(
            "Could not connect to FastAPI."
        ) from exc

    except requests.exceptions.Timeout as exc:
        raise RuntimeError(
            "FastAPI health request timed out."
        ) from exc

    except requests.exceptions.RequestException as exc:
        raise RuntimeError(
            f"Health request failed: {exc}"
        ) from exc


def call_predict(
    transaction: dict,
    api_url: str,
    explain: bool = True
) -> dict:
    """
    Send one transaction to the FastAPI /predict endpoint.
    """

    try:
        response = requests.post(
            f"{api_url}/predict",
            params={"explain": explain},
            json=transaction,
            timeout=60
        )

        return _handle_response(response)

    except requests.exceptions.ConnectionError as exc:
        raise RuntimeError(
            "Could not connect to FastAPI. Make sure the API is running."
        ) from exc

    except requests.exceptions.Timeout as exc:
        raise RuntimeError(
            "The prediction request timed out."
        ) from exc

    except requests.exceptions.RequestException as exc:
        raise RuntimeError(
            f"Prediction request failed: {exc}"
        ) from exc


def call_predict_batch(
    transactions: list[dict],
    api_url: str
) -> dict:
    """
    Send multiple transactions to the /predict-batch endpoint.
    """

    try:
        response = requests.post(
            f"{api_url}/predict-batch",
            json={"transactions": transactions},
            timeout=180
        )

        return _handle_response(response)

    except requests.exceptions.ConnectionError as exc:
        raise RuntimeError(
            "Could not connect to FastAPI. Make sure the API is running."
        ) from exc

    except requests.exceptions.Timeout as exc:
        raise RuntimeError(
            "The batch prediction request timed out."
        ) from exc

    except requests.exceptions.RequestException as exc:
        raise RuntimeError(
            f"Batch prediction request failed: {exc}"
        ) from exc


def call_model_info(api_url: str) -> dict:
    """
    Retrieve model metadata from the /model-info endpoint.
    """

    try:
        response = requests.get(
            f"{api_url}/model-info",
            timeout=30
        )

        return _handle_response(response)

    except requests.exceptions.ConnectionError as exc:
        raise RuntimeError(
            "Could not connect to FastAPI."
        ) from exc

    except requests.exceptions.Timeout as exc:
        raise RuntimeError(
            "The model-info request timed out."
        ) from exc

    except requests.exceptions.RequestException as exc:
        raise RuntimeError(
            f"Model-info request failed: {exc}"
        ) from exc