# API security

An assessment of version 1.0.0 against the [OWASP API Security Top 10 2023](https://owasp.org/API-Security/editions/2023/en/0x11-t10/). The project made it itself on 25 December 2026, by reading the code. It is not a penetration test, and nobody outside the project has checked it.

**In short:** the service checks what it is sent, and does not check who sends it. It has no authentication, no rate limit and no TLS. It must not be exposed without a gateway that adds them ([record 0023](decisions/0023-leave-access-control-to-a-gateway.md)). This repository does not contain one.

## What is there to protect

| Endpoint | What it gives | Who should reach it |
|---|---|---|
| `POST /predict` | a decision, a probability and up to 3 reasons for the answers in the request | the lender's own application |
| `GET /health`, `GET /ready` | alive or not, and the model version | the cluster |
| `GET /metrics` | counts, response times, the distribution of the scores, the model version | the monitoring system |
| `GET /` | a redirect to `/docs` | developers |
| `GET /docs`, `GET /redoc`, `GET /openapi.json` | the description of the API | developers |

All of them answer on port 8000, to everyone who can reach it. With `PREDICTION_LOG` set, the service also writes every applicant's answers to a file. The Kubernetes deployment does not set it.

## The ten risks

"Met" means that this repository covers the risk. "Not met" means that a control is missing, also when a gateway is meant to add it.

| Risk | Applies | What protects now | What is missing | Verdict | Decision |
|---|---|---|---|---|---|
| API1 Broken object level authorization | no | No endpoint takes the ID of an object. `request_id` is only given out, and nothing can be looked up with it | | not applicable | assess it again if an endpoint ever returns a stored decision |
| API2 Broken authentication | yes | nothing | any authentication, for users and for other services in the cluster | not met | left to a gateway, [record 0023](decisions/0023-leave-access-control-to-a-gateway.md) |
| API3 Broken object property level authorization | yes | Unknown fields and protected attributes are refused, and the response has a fixed schema (`test_invalid_input_is_rejected` in [test_serve.py](../tests/test_serve.py)). Errors name the field and never repeat the value | | met | keep |
| API4 Unrestricted resource consumption | yes | A body over 16 KiB gets a 413, also without a `Content-Length` header (`test_an_oversized_body_is_refused`). One request scores one applicant, about 100 rows for the model. A container gets at most 768 MiB of memory ([k8s.yaml](../deploy/k8s.yaml)) | a rate limit, a time limit for a client that sends slowly, a CPU limit, and a limit on the size of the prediction log | partly met | the size limit is in the service, rate and time limits are left to a gateway, [record 0023](decisions/0023-leave-access-control-to-a-gateway.md) |
| API5 Broken function level authorization | yes | No endpoint changes anything: the champion moves in the registry only | `/metrics` and `/docs` are for operators and developers, and everyone who reaches `/predict` can read them | not met | a gateway exposes `/predict` only, [record 0023](decisions/0023-leave-access-control-to-a-gateway.md) |
| API6 Unrestricted access to sensitive business flows | yes | A risky applicant is never refused by the model alone, and goes to a person | Someone can send many variants of an application, find the answers that lead to `approve`, or copy the model from its probabilities. Nothing notices it | not met | left to a gateway (who, and how often) and to the lender, who has to verify the answers |
| API7 Server side request forgery | no | No field is a URL, and the service fetches nothing because of a request. `MODEL_URI` is set by the operator | | not applicable | assess it again if an input is ever a link |
| API8 Security misconfiguration | yes | The namespace enforces the Restricted profile, and CI shows that it refuses a privileged pod. Non-root user, read-only file system, no service account token. CI blocks a HIGH or CRITICAL vulnerability that has a fix ([ci.yml](../.github/workflows/ci.yml)). Errors contain no stack trace. A score that is not a finite number gives a 500 with a fixed text and no decision (`test_a_score_that_is_not_finite_gives_no_decision`) | TLS, and `Cache-Control: no-store` on a response about a person. `/docs` is on in the image. There is no CORS policy, so a browser on another site cannot read the answers | partly met | TLS and the closed paths are left to a gateway, [record 0023](decisions/0023-leave-access-control-to-a-gateway.md) |
| API9 Improper inventory management | yes | The OpenAPI description comes from the code, a test keeps the version numbers equal, and only the latest version is supported ([SECURITY.md](../SECURITY.md)). The table above lists the endpoints | a plan for retiring a version, and rules for how long the prediction log is kept and who gets it | partly met | accepted while there is one version and no user. A lender has to write both |
| API10 Unsafe consumption of APIs | yes | The image calls no other service: the model is inside. A service that reads from a registry loads only skops files with allowed types, and keeps the old model if the registry fails or the new model gives no finite score for a made-up applicant. Since 0.6.0 the promotion step uses the same loader ([test_registry.py](../tests/test_registry.py)). The data comes over HTTPS with a pinned hash | The threshold and the feature list come from the registry without a signature, so someone who can write to the registry can change decisions | partly met | accepted for the image, whose provenance is signed. Protect write access to a shared registry |

Two risks do not apply. Of the other eight, one is met, four are partly met and three are not met.

## Personal data in the prediction log

`PREDICTION_LOG` is off by default. When it is on, each line has the 17 answers of one applicant with the decision, the reasons and the time. From version 0.6.0 a new file can be read only by the user that runs the service (`test_only_the_owner_can_read_a_new_prediction_log`). A file that already exists keeps its permissions. The log is not encrypted, it is not rotated, and nothing deletes old lines. Whoever switches it on has to settle that first.
