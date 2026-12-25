# API security

Version 2.0.0 against the [OWASP API Security Top 10 2023](https://owasp.org/API-Security/editions/2023/en/0x11-t10/). The project made this assessment itself on 25 December 2026, by reading the code. It was written for 1.0.0, and the rows on input and scores were checked again for 2.0.0. It is not a penetration test, and nobody outside has checked it.

**In short:** the service checks what it is sent, and not who sends it. It has no authentication, no rate limit and no TLS. It must not be exposed without a gateway that adds them ([record 0023](decisions/0023-leave-access-control-to-a-gateway.md)), and this repository does not contain one.

| Endpoint | What it gives | Who should reach it |
|---|---|---|
| `POST /predict` | a decision, a probability and reasons | the lender's own application |
| `GET /health`, `GET /ready` | alive or not, the version and the training run of the model | the cluster |
| `GET /metrics` | counts, response times, the distribution of the scores | the monitoring system |
| `GET /`, `/docs`, `/redoc`, `/openapi.json` | the description of the API | developers |

All of them answer to everyone who can reach port 8000.

## The ten risks

"Not met" means that a control is missing, also when a gateway is meant to add it.

| Risk | What protects now | What is missing | Verdict |
|---|---|---|---|
| API1 Object level authorization | no endpoint takes the ID of an object | | not applicable |
| API2 Authentication | nothing | any authentication, for users and for services in the cluster | not met |
| API3 Object property level authorization | unknown fields, protected attributes, and `true` or text in place of a number are refused, and errors never repeat a value | | met |
| API4 Resource consumption | a body over 16 KiB gets a 413, one request scores one applicant, 768 MiB of memory | a rate limit, a time limit for a slow client, a CPU limit, a limit on the size of the prediction log | partly met |
| API5 Function level authorization | no endpoint changes anything | everyone who reaches `/predict` can read `/metrics` and `/docs` | not met |
| API6 Sensitive business flows | a risky applicant goes to a person | nothing notices someone who sends many variants to find the answers that lead to `approve`, or copies the model. The lender has to verify the answers | not met |
| API7 Server side request forgery | no field is a URL | | not applicable |
| API8 Security misconfiguration | Restricted profile enforced, non-root, read-only file system, no cluster token, vulnerability scan, no stack trace, no decision on a score that is not a probability, and `review` for an answer that the model never saw | TLS and `Cache-Control: no-store`. `/docs` is on in the image. There is no CORS policy, so a browser on another site cannot read answers | partly met |
| API9 Inventory management | the description comes from the code, and only the latest version is supported | a plan for retiring a version, rules for who gets the prediction log and how long it is kept | partly met |
| API10 Consumption of APIs | the image calls no other service. A model from a registry is loaded with an allow-list of types | threshold and feature list come from a registry without a signature, so whoever can write there can change decisions. Protect write access | partly met |

What is missing in API2, 4, 5, 6 and 8 is left to a gateway. API9 is accepted while there is one version and no user, API10 for the image, whose provenance is signed. Assess API1 and API7 again if an endpoint ever returns a stored decision or takes a link.

## Personal data in the prediction log

`PREDICTION_LOG` is off by default, also in the Kubernetes deployment. When it is on, each line has the 17 answers of one applicant with the decision, the reasons and the time. Only the user that runs the service can read a new file, but an existing file keeps its permissions. The log is not encrypted or rotated, and nothing deletes old lines. Whoever switches it on has to settle that first.
