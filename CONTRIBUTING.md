# Contributing

This project welcomes contributions and suggestions.

## Contributor License Agreement

Most contributions require you to agree to a Contributor License Agreement (CLA) declaring that you
have the right to, and actually do, grant us the rights to use your contribution. For details, visit
[https://cla.opensource.microsoft.com](https://cla.opensource.microsoft.com).

When you submit a pull request, a CLA bot will automatically determine whether you need to provide a
CLA and decorate the PR appropriately (e.g., status check, comment). Simply follow the instructions
provided by the bot. You will only need to do this once across all repos using our CLA.

## Code of Conduct

This project has adopted the [Microsoft Open Source Code of Conduct](https://opensource.microsoft.com/codeofconduct/).
For more information see the [Code of Conduct FAQ](https://opensource.microsoft.com/codeofconduct/faq/)
or contact [opencode@microsoft.com](mailto:opencode@microsoft.com) with any additional questions or comments.

## Before you open a pull request

1. Open an issue describing the change, unless it is a small fix. This is a teaching repository, so
   changes that add complexity need to earn it pedagogically as well as technically.
2. Keep each pattern readable top to bottom. Comments explain *why*, not *what*.
3. Do not introduce API keys, connection strings, or any other secret. All Azure access goes through
   `DefaultAzureCredential`.

## Development workflow

```bash
uv sync --all-extras     # install dependencies (or: make install)
make setup               # start local pgvector Postgres, create schema, ingest corpus
uv run arag doctor       # verify every connection

make lint                # ruff check src patterns tests eval
make fmt                 # ruff format + autofix
make test                # pytest — no Azure calls required
```

`make test` and `make lint` must both pass before a pull request is reviewed. The test suite is
designed to run without any Azure resources; if a change requires live Azure calls to test, mock the
client instead of adding a networked test.

## Pull request checklist

- [ ] `make lint` passes
- [ ] `make test` passes
- [ ] Documentation in `README.md` and `docs/` updated if behaviour changed
- [ ] No secrets, real customer data, or non-fictional corpus content added
- [ ] Bicep changes validated with `azd provision --preview` or `az deployment sub what-if`

## Trademarks

This project may contain trademarks or logos for projects, products, or services. Authorized use of
Microsoft trademarks or logos is subject to and must follow
[Microsoft's Trademark & Brand Guidelines](https://www.microsoft.com/legal/intellectualproperty/trademarks/usage/general).
Use of Microsoft trademarks or logos in modified versions of this project must not cause confusion or
imply Microsoft sponsorship. Any use of third-party trademarks or logos is subject to those
third-party's policies.
