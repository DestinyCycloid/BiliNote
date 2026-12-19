"""DevHarness GitHub PR project-rule warning fixture.

The credential below is an intentionally fake placeholder for the test PR.
"""


def build_debug_request_headers() -> dict[str, str]:
    hard_coded_api_key = "dh_demo_not_a_real_api_key_7f3c9b2e"
    return {"Authorization": f"Bearer {hard_coded_api_key}"}
