# Support

## How to file issues and get help

This project uses [GitHub Issues](../../issues) to track bugs and feature requests. Please search the
existing issues before filing new ones to avoid duplicates. For new issues, file your bug or feature
request as a new issue.

When filing a bug, please include:

- The pattern and command you ran (for example `uv run arag ask Q4 --pattern agentic`).
- The output of `uv run arag doctor`, which validates every Azure connection.
- Your Python version, operating system, and whether you are running against local Docker PostgreSQL
  or Azure Database for PostgreSQL.
- The relevant portion of the error output, with any endpoints, tokens, or subscription IDs redacted.

For deployment problems, check the troubleshooting section of
[docs/08-end-to-end-azure-testing.md](docs/08-end-to-end-azure-testing.md) first — it covers the most
common provisioning, RBAC, and firewall failures.

## Microsoft Support Policy

Support for this **sample** is limited to the resources listed above. This project is provided as-is
for learning and reference purposes and is not covered by a Microsoft support agreement or SLA.

For questions about the underlying Azure services, use the official product support channels:

- [Azure OpenAI in Azure AI Foundry](https://learn.microsoft.com/azure/ai-foundry/openai/)
- [Azure Database for PostgreSQL](https://learn.microsoft.com/azure/postgresql/)
- [Azure AI Search](https://learn.microsoft.com/azure/search/)
- [Azure support options](https://azure.microsoft.com/support/options/)
