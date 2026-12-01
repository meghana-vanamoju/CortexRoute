from cortexroute.dashboard.api_client import ApiClient


def test_api_client_builds_urls() -> None:
    c = ApiClient(base_url="http://127.0.0.1:8000/")
    assert c._url("/health") == "http://127.0.0.1:8000/health"
