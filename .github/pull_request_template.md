## What changed

## Eval impact

- Mode used for any numbers below (mock / live / replay):
- `make eval` summary (pass rate, gate):
- `make compare` regressions / fixes, if prompts, cases or checks changed:

## Checklist

- [ ] `make lint` and `make test` pass
- [ ] New or changed checks have a known-good and a known-bad test
- [ ] New cases have human-written reference answers and pass the oracle test
- [ ] No credentials, `.env` files or mock-generated cassettes committed
- [ ] Mock results are not described as Claude results
- [ ] Threshold changes in `evals/config.yaml` are justified above
