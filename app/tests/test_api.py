"""API tests: the service as a client (browser, Kubernetes, traffic-gen) sees it."""
import config

# Fields every request log line must carry: ELK, the canary gate and the
# watcher all depend on them.
REQUIRED_LOG_FIELDS = {"ts", "event", "req", "method", "ep", "user", "status",
                       "latency_ms", "version", "commit", "track", "pod"}


# ------------------------------------------------------------------ probes
def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json() == {"status": "ok"}


def test_ready_once_model_loaded(client):
    r = client.get("/ready")
    assert r.status_code == 200 and r.json()["status"] == "ready"


def test_version_reports_build_info(client):
    body = client.get("/version").json()
    assert body == {"version": config.APP_VERSION, "commit": config.GIT_COMMIT,
                    "track": config.TRACK, "pod": config.POD_NAME}


# --------------------------------------------------------------- recommend
def test_recommend_known_user(client):
    r = client.get("/recommend", params={"user_id": 1, "n": 5})
    assert r.status_code == 200
    body = r.json()
    assert body["cold_start"] is False
    assert len(body["recommendations"]) == 5
    assert {"movie_id", "title", "genres", "score"} <= body["recommendations"][0].keys()
    assert body["because_you_liked"]
    assert body["served_by"]["version"] == config.APP_VERSION


def test_recommend_unknown_user_is_cold_start(client):
    body = client.get("/recommend", params={"user_id": 987654}).json()
    assert body["cold_start"] is True
    assert len(body["recommendations"]) == config.DEFAULT_TOP_N


def test_recommend_rejects_bad_input(client):
    assert client.get("/recommend", params={"user_id": "abc"}).status_code == 422
    assert client.get("/recommend", params={"user_id": 0}).status_code == 422
    assert client.get("/recommend", params={"user_id": 1, "n": 999}).status_code == 422
    assert client.get("/recommend").status_code == 422


def test_response_headers_identify_build(client):
    r = client.get("/recommend", params={"user_id": 1})
    assert r.headers["X-App-Version"] == config.APP_VERSION
    assert r.headers["X-Track"] == config.TRACK
    assert len(r.headers["X-Request-ID"]) == 8


# ----------------------------------------------------------- other routes
def test_feedback_is_accepted(client):
    r = client.post("/feedback", json={"user_id": 1, "movie_id": 318})
    assert r.status_code == 200 and r.json() == {"ok": True}


def test_feedback_validation(client):
    assert client.post("/feedback", json={"user_id": 1}).status_code == 422


def test_users_list(client):
    users = client.get("/users", params={"n": 5}).json()["users"]
    assert len(users) == 5 and all(u["ratings"] > 0 for u in users)


def test_index_page_shows_version(client):
    r = client.get("/")
    assert r.status_code == 200
    assert config.APP_VERSION in r.text
    assert "{{VERSION}}" not in r.text


# ----------------------------------------------------------------- logging
def test_every_request_writes_one_json_log_line(client, logs):
    client.get("/recommend", params={"user_id": 1})
    assert len(logs) == 1
    line = logs[0]
    assert REQUIRED_LOG_FIELDS <= line.keys()
    assert line["event"] == "request" and line["ep"] == "/recommend"
    assert line["status"] == 200 and line["user"] == 1
    assert isinstance(line["latency_ms"], float)


def test_feedback_log_carries_movie(client, logs):
    client.post("/feedback", json={"user_id": 7, "movie_id": 1})
    assert logs[0]["user"] == 7 and logs[0]["movie"] == 1


def test_probes_are_not_logged(client, logs):
    client.get("/health")
    client.get("/ready")
    assert logs == []


# ------------------------------------------------------------------ faults
def test_injected_errors_return_500_and_are_logged(client, logs, faults):
    faults(error_rate=1.0)
    r = client.get("/recommend", params={"user_id": 1})
    assert r.status_code == 500
    assert logs[0]["status"] == 500 and logs[0]["level"] == "error"
    assert "error" in logs[0]


def test_faults_do_not_affect_health_probes(client, faults):
    faults(error_rate=1.0)
    assert client.get("/health").status_code == 200
    assert client.get("/ready").status_code == 200


def test_injected_latency(client, logs, faults):
    faults(extra_latency_ms=120)
    client.get("/recommend", params={"user_id": 1})
    assert logs[0]["latency_ms"] >= 120
