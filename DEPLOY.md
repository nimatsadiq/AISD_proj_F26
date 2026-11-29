# Deploying the prediction service
 
What gets deployed is `serve/`, the thin HTTP layer that reads the precomputed
prediction store. The model is not in the image. Training runs separately, on a
schedule, in `.github/workflows/monthly-warnings.yml`.
 
That split is the design decision, not an accident: the serving container has
no scikit-learn, no pandas and no training data, so it is small, it starts in
under a second, and a dependency change in the modelling stack cannot break the
live endpoint.
 
## Secrets
 
There are none. The service reads one local JSON file and makes no outbound
calls, so there is no key, token or connection string anywhere in this repo or
in the image. Nothing needs to be injected at runtime.
 
The only credential in the whole project is the AWS key pair used to reach the
EC2 instance, which lives on your laptop as a `.pem` file and is never
committed. `.gitignore` excludes `*.pem`.
 
## 1. Build and test locally first
 
Debug on the laptop, where it is free.
 
```bash
docker build -t spike-watch .
docker run -d -p 8000:8000 --name spike spike-watch
 
curl http://localhost:8000/health
curl "http://localhost:8000/warnings?k=5"
open http://localhost:8000/docs          # interactive schema
 
python -m serve.bench --out bench_local.json
 
docker stop spike && docker rm spike
```
 
If `/health` reports `"stale": true`, the prediction store is behind. Refresh it
before deploying:
 
```bash
python -m src.make_warnings
```
 
## 2. Deploy to AWS EC2
 
This follows the course cloud-credits guide, Part C step 3B.
 
**Launch the instance.** EC2 → Launch instance. Amazon Linux 2023,
`t3.micro` (Free Tier eligible). Create a key pair and download the `.pem`.
Under Network settings allow **SSH (22) from My IP** and **HTTP (80) from
anywhere**. Launch, then copy the Public IPv4 address.
 
**Install Docker.**
 
```bash
chmod 400 my-key.pem
ssh -i my-key.pem ec2-user@<PUBLIC_IP>
 
sudo dnf install -y docker git
sudo systemctl enable --now docker
sudo usermod -aG docker ec2-user
exit                                   # log out and back in for the group
```
 
**Build and run.**
 
```bash
ssh -i my-key.pem ec2-user@<PUBLIC_IP>
 
git clone https://github.com/nimatsadiq/AISD_proj_F26.git
cd AISD_proj_F26
docker build -t spike-watch .
docker run -d --restart unless-stopped -p 80:8000 --name spike spike-watch
 
curl http://localhost/health
```
 
**Check it from outside.** In a browser: `http://<PUBLIC_IP>/docs`
 
That URL is the deliverable. Put it on the evaluation form.
 
**Benchmark the deployed endpoint.** From your laptop:
 
```bash
python -m serve.bench --url http://<PUBLIC_IP> --n 200 --out bench_cloud.json
```
 
Commit both `bench_local.json` and `bench_cloud.json`. The gap between them is
network round trip, not compute, and being able to say that is the point of
having both.
 
**Redeploying after a push:**
 
```bash
cd AISD_proj_F26 && git pull
docker build -t spike-watch . && docker stop spike && docker rm spike
docker run -d --restart unless-stopped -p 80:8000 --name spike spike-watch
```
 
## 3. Cost
 
This table described the old 750-hour Free Tier and `us-east-1` rates, neither
of which applies to this account. Corrected 29 November against the actual
plan and region.
 
The account is on Amazon's **credits-based Free Plan**: $100 of credit with a
fixed expiry, not 750 hours a month for twelve months. Credits are spent at
normal on-demand rates, so the right way to read this is how fast the $100
drains rather than what is free.
 
Region is `eu-north-1` (Stockholm), where `t3.micro` on-demand is
**$0.0108/hour**, not the `us-east-1` rate quoted before.
 
| Item | Rate | Monthly |
|---|---|---|
| EC2 `t3.micro`, 24/7 | $0.0108/h in `eu-north-1` | ~$7.88 |
| EBS 8 GB gp3 | ~$0.08/GB-month | ~$0.65 |
| Data out | first 100 GB/month free | ~$0 at this volume |
| GitHub Actions | public repository, unmetered | $0 |
| **Total** | | **~$8.53/month** |
 
So the $100 of credit covers roughly **eleven and a half months** of running
this continuously, and the meter runs whether or not anyone opens the page.
Stopping the instance between demos stops the EC2 charge; the Elastic IP and
the 8 GB volume keep costing while it is stopped, which is a few cents a day.
 
The compute that produces the predictions costs nothing at all. Training runs
in GitHub Actions, which is unmetered on public repositories, and the monthly
job takes about twelve minutes including the ablation and stress audits.
 
Worth saying out loud: the whole system costs under ten dollars a month to
run, and the model never needs a GPU or a cluster. That matters because the
organisation that would use it is a humanitarian agency, not a tech company.
 
## 3b. Measured latency
 
From `bench_cloud.json`, 200 requests per endpoint against the service on the
instance itself, so this is compute with no network in the way:
 
| Endpoint | p50 | p95 | p99 |
|---|---|---|---|
| `/health` | 1.4 ms | 1.5 ms | 2.0 ms |
| `/warnings` | 1.5 ms | 1.6 ms | 2.5 ms |
| `/warnings?k=20` | 1.6 ms | 1.6 ms | 2.4 ms |
| `/performance` | 1.3 ms | 1.5 ms | 2.4 ms |
 
Single-digit milliseconds, because the service does no modelling: it reads one
small JSON file into memory at startup and answers from it. That is the batch
architecture paying off, and it is why a `t3.micro` is enough.
 
From outside AWS the same calls take roughly 250 ms. That difference is
network travel between the client and Stockholm, not work done by the service,
which is the distinction worth being able to make.
 
There is still no latency **budget**, only a measurement. Nobody has said what
would count as too slow, and for a monthly planning tool the honest answer is
that almost nothing would.
 
**Azure alternative,** if the AWS card verification is a problem. Azure for
Students is $100 with no credit card, and the deploy is one command:
 
```bash
az login
az containerapp up --name spike-watch --resource-group rg-aisd-spike \
  --location westeurope --source . --ingress external --target-port 8000
```
 
## 4. Before the evaluation
 
- [ ] `/health` returns `"status": "ok"`, not `"degraded"`
- [ ] `/docs` loads in a browser from a machine that is not yours
- [ ] `bench_cloud.json` committed, with p50 and p95 you can quote (done: p50 1.3-1.6 ms)
- [ ] `git grep -i "aws_secret\|api_key\|password"` returns nothing
- [ ] `*.pem` is in `.gitignore` and no key is in the repo
- [ ] the instance has `--restart unless-stopped`, so a reboot does not kill the demo
 
