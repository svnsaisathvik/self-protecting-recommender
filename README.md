# Self-Protecting Recommender Platform

CSE 816 Software Production Engineering, Final Project (Domain: **AIOps**)

A small movie recommender (FastAPI + MovieLens) delivered through a full DevOps pipeline,
with an AIOps layer that decides whether each release is safe, rolls back bad releases,
tells load problems apart from bad deploys, and explains incidents in plain English.

## Architecture

```
git push ─► GitHub ─webhook─► Jenkins ─► pytest ─► docker build ─► Docker Hub
                                                                       │
                                     Ansible (roles) ◄─────────────────┘
                                            │
                    ┌───────────── Kubernetes (minikube) ─────────────┐
                    │  recommender stable pods (HPA 2-6)               │
                    │  recommender canary pod                          │
                    │  canary-gate · watcher · chatops · traffic-gen   │
                    └──────────────┬──────────────────────────────────┘
                                   │ JSON logs (Filebeat)
                                   ▼
                       Logstash ─► Elasticsearch ─► Kibana
                                   ▲
              AIOps components read logs from here and act via the Kubernetes API
```

| Layer | Tools |
|---|---|
| Version control | Git, GitHub |
| CI/CD | Jenkins pipeline + GitHub webhook (via ngrok) |
| Containers | Docker, Docker Compose, Docker Hub |
| Config management | Ansible (roles) |
| Orchestration / scaling | Kubernetes (minikube), HPA, metrics-server |
| Logging / monitoring | Filebeat, Logstash, Elasticsearch, Kibana |
| Secrets | HashiCorp Vault |
| App | Python, FastAPI, NumPy (item-kNN) |
| AIOps | scikit-learn (Isolation Forest), SciPy (KS test), Kubernetes Python client, Groq LLM |

## Repository layout

| Path | What lives there |
|---|---|
| `app/` | Recommender service, model, web page, tests |
| `aiops/` | Canary gate, watcher, ChatOps bot, shared helpers |
| `k8s/` | Kubernetes manifests |
| `ansible/` | Playbooks and roles (setup + deployment) |
| `infra/` | ELK stack config, Kibana dashboards |
| `loadtest/` | Locust load test |
| `Jenkinsfile` | CI/CD pipeline |

## Progress

- [x] Step 1: Repo and architecture
- [ ] Step 2: Recommender app
- [ ] Step 3: Tests, Docker, Compose
- [ ] Step 4: Kubernetes manifests
- [ ] Step 5: Ansible roles + Vault
- [ ] Step 6: Jenkins pipeline + webhook
- [ ] Step 7: ELK + Kibana
- [ ] Step 8: Canary gate
- [ ] Step 9: Watcher (rollback vs scale)
- [ ] Step 10: Load test vs bad deploy
- [ ] Step 11: ChatOps bot
- [ ] Step 12: Final dashboard + demo
