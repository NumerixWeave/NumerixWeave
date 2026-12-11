# Security policy

## Supported versions

Security fixes are made for the latest 0.x release of each package:
`nw-ticonstit`, `nw-tisolvers`, `nw-tiprpo`, `nw-tidist` (experimental),
`nw-capabilities`, `nw-tifem`, `nw-tifft`, `nw-tipf` and the `numerixweave-engine`
bundle. Older releases do not receive
fixes; please upgrade first.

## Reporting a vulnerability

Do not open a public issue or discussion for a security problem. Send an e-mail
to **shmuliko@technion.ac.il** with:

- the package and version, and the operating system and Python version;
- a description of the problem and its impact;
- the smallest input (config, mesh or script) that reproduces it.

## What to expect

You should get an acknowledgement within a week. The maintainers will confirm
whether they can reproduce the problem and tell you how they plan to handle it.
A fix is released as a new version of the affected package, and the report is
credited in the release notes unless you prefer otherwise. This is a research
project maintained by a small team, so we cannot promise fixed response times
beyond the acknowledgement.

## Scope and trust model

NumerixWeave packages run simulation configurations and load mesh, YAML, NPZ and
other input files. They are research software and are **not hardened against
untrusted input**. Do not run a config, a mesh or a microstructure file from a
source you do not trust, and do not expose the packages or the capability service
(`nw-capabilities`) to untrusted users or networks. Problems that need such
input to be attacker-controlled are generally bugs rather than vulnerabilities,
and can be reported as ordinary issues. Reports about the packaging, the build
or the release process are in scope for this policy.
