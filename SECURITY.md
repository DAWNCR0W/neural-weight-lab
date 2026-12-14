# Security policy

## Reporting a vulnerability

Use **Report a vulnerability** on the
[Security advisories page](https://github.com/DAWNCR0W/neural-weight-lab/security/advisories)
when GitHub offers the private reporting form. If the form is unavailable,
open a public issue asking for a private contact and omit vulnerability
details from the issue.

Include the affected version from `nwl --version` or the commit SHA, the
operating system, a minimal reproduction with synthetic input, and the
impact you observed. Remove session tokens, credentials, private checkpoint
data, and personal information from the report.

## Local operation

The workbench is designed for a single user on a trusted computer. Keep
the default loopback bind. User accounts, remote authentication, and
multi-user isolation are outside its scope. Use SafeTensors checkpoints
from sources you trust. Keep the token returned by `/api/state`, local model
files, and experiment data private.
