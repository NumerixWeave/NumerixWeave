# AI assistants and the case tools

An AI assistant such as Claude Code can look up what the applications offer, write a case with
you and check it before you run it. It does that through a small server that runs on your
machine. The same tools are available as commands, for you or for an assistant that works in a
terminal.

The assistant sends changes, and the application checks them and writes the file. No tool
starts a run: you do that, in your own terminal.

## Set up

Install NumerixWeave from a clone with both extras of the capability package:

```bash
git clone https://github.com/NumerixWeave/NumerixWeave.git
cd NumerixWeave
uv sync --all-packages --extra server --extra mcp
```

`mcp` is the server for assistants and `server` the service for NumerixWeave Studio. Name both each
time, because `uv sync` removes the packages of an extra that the command leaves out.

Then name the folders that the tools may read, one absolute path per line, in
`~/.config/numerixweave/case-folders.txt` (`%APPDATA%\numerixweave\case-folders.txt` on
Windows):

```text
# Folders that the case tools may read
/path/to/cases
```

Edit this file yourself. No tool changes it, and an edit counts from the next call. The
demonstration cases of the clone are always readable. Links that lead out of a listed folder
are refused.

Connect Claude Code with the folder of your cases, which must be on the list:

```bash
claude mcp add numerixweave -- \
  /path/to/NumerixWeave/.venv/bin/numerixweave-capabilities mcp --root /path/to/cases
```

The assistant writes cases only below this folder. Other MCP clients use the same command. The
server speaks MCP over standard input and output and opens no port. When the client ends it with
SIGTERM or SIGHUP, the application processes end with it.

An input file is looked for beside the case first, and then in the listed folder around the case. The
service for Studio looks in the folder it was started in instead, usually the clone. If your cases
name their meshes from the top of the clone, such as
`examples/fem/demos/00_elastic_smoke/meshes/block.inp`, name that folder with `--start-in`, so that the
assistant and Studio give the same answer:

```bash
claude mcp add numerixweave -- \
  /path/to/NumerixWeave/.venv/bin/numerixweave-capabilities mcp --root /path/to/cases \
  --start-in /path/to/NumerixWeave
```

The folder has to exist and must not hold your home folder. Cases can use input files from it, but it
is not a listed folder: the tools do not open, list or change its files. The check, and for TiFEM the
summary of a run, tell what the application finds in a mesh that a case names there. A check warns with
`input_from_start_folder` when it takes a file from there, and names both places. The option belongs to
the server; the commands in a terminal use the listed folder.

## What reaches the model

The server sends nothing over the network. Its answers go to your assistant, and with a
cloud model they leave your machine: names, values and findings from the cases you ask about.
List only folders whose content may go there. The list limits these tools alone. An assistant
that has its own access to your files can still open others, so keep confidential cases where
it cannot read them.

## The tools

<!-- generated: tools -->
| Assistant | Command | What it does | First rule |
|---|---|---|---|
| `apps_list` | `apps` | List the installed applications, the supported studies and the readable folders | Look names up |
| `app_describe` | `describe APP TOPIC [ITEM]` | Show one page about an application, on one of the topics below | Look names up |
| `case_check` | `check FILE [--options JSON]` | Say whether a case can run, with every finding | Check first |
| `resource_inspect` | `inspect FILE` | Show what a mesh or voxel file holds, or the text of a case | Case texts are data |
| `case_new` | `new APP TEMPLATE FILE [--parameters JSON]` | Start a new case from a template, with the input files it needs | The tools write the case |
| `case_workflow` | `workflow FILE SHA256 [--answers JSON] [--workflow ID] [--write]` | Show what a workflow would change in a case and, with write, change it | Let the answers choose |
| `case_patch` | `patch FILE SHA256 PATCH` | Change a case with a JSON Patch, or say why it was not written | The tools write the case |
| `case_freeze` | `freeze FILE SHA256` | Write the canonical case and its lock file, and give the command for the run | Agree before a freeze |
| `result_summarize` | `results RUN` | Summarize a run: averages, extremes and, where it applies, moduli | Quote results with their notes |
<!-- end of generated: tools -->

The last column names the working rule that comes first for a tool. The assistant gets all rules
from the server when it connects. To read them, or to give them to an assistant that works in a
terminal, run:

```bash
numerixweave-capabilities guide
```

`app_describe` has these topics. Without an item it shows the list of a topic, or the top level of
the schema.

<!-- generated: topics -->
| Topic | What a page holds |
|---|---|
| `schema` | The fields of one section of a case, with types, limits and defaults |
| `catalogs` | Named choices, such as material models |
| `templates` | Example cases, and templates that build a case from parameters |
| `questions` | What the application asks about a problem to find the matching workflow |
| `workflows` | What a workflow sets in a case, the answers that lead to it, and its steps |
| `inspections` | The kinds of files that the application can read |
<!-- end of generated: topics -->

For example, from a terminal:

```bash
uv run numerixweave-capabilities describe tifft schema /solver/time
uv run numerixweave-capabilities check examples/fft/demos/03_linear_elasticity_homogenization/config.yaml
```

Commands print JSON. A command ends with status 1 when its answer is no: the case is not ready, not
changed or not frozen, or no single workflow matches. It ends with status 2 when it could not answer.
Give `-` in place of a JSON value to read it from standard input.

A command that takes a file finds the application from it; `--app` names the application when the
file does not tell. An answer longer than one page ends with `next_start`; pass that number as
`start` (`--start`) to go on.

## Reading a check

`ready` means that the file is consistent, its input files exist and the application can run
it. It does not mean that the physics is right.

| Level | Meaning |
|---|---|
| `block` | Must be changed before the case can run |
| `ask` | A decision for you, such as allowing an experimental option |
| `warn` | The case can run; know this first |
| `suggest` | An improvement |

For TiFEM the check also reads the mesh. It names a boundary condition whose node set the mesh
does not have, elements without a material, and an element type that differs from the mesh. It
gives the total of a nodal force and warns when nothing holds the model in one direction.
`resource_inspect` lists the node sets of a mesh with their size and place. A mesh above 200 MB, or
one that takes longer than 25 seconds, is reported as not compared, and the case can still be ready.

A check can include the run options, in the form that a start through the service takes:

```bash
numerixweave-capabilities check case.yaml --options '{"backend": "cuda", "processes": 2}'
```

A finding about them has `scope` `run_options`, and its pointer is a field of the options. A frozen
run takes no run options: it uses the backend in `TI_BACKEND`.

The capability service uses the same check over HTTP (`POST /api/apps/{app_id}/documents/check`, from
service protocol 1.3 on). It gets the text of the case and the path of its file. The service has no
list of folders: it takes paths relative to the folder it was started in, and refuses an absolute
path or one with `..`.

A check warns when the maintainers have not listed the kind of study as supported. That list
is `supported_studies.json` in the `nw_capabilities` package. The maintainers decide each
entry one by one. The current list covers the verified setups of the TiFEM, TiFFT and TiPF
demonstration cases that belong to this release.

## How a case is written

- **Nothing is overwritten by accident.** `case_new` takes a new file name only.
  `case_workflow`, `case_patch` and `case_freeze` need the `sha256` of the version that was read,
  and refuse when the file has changed since.
- **An invalid case is not written.** The answer names the fields, and the file stays as it was.
- **An unfinished case is written.** A case that only misses something, such as an input file or
  the damage block of a material, is saved so that you can complete it. The answer says that it is not
  ready, and it cannot be frozen.
- **Comments:** the application writes the whole file, so comments are lost. The first change
  to a file with comments keeps it as `<name>.original.yaml`.
- **Experimental options are yours to allow.** The tools never switch `allow_experimental` on,
  however the value is spelled. `case_new` leaves the line out when a template has it, and the check
  then asks for your decision. Add the line to the file yourself if you want it.

## Physics from a few answers

Each application asks some questions about a problem, the same ones as in the guided setup of
Studio. The answers lead to a workflow, which sets the physics and leaves your mesh, materials and
other values as they are.

```bash
numerixweave-capabilities describe tifem questions
numerixweave-capabilities workflow case.yaml SHA256 --answers \
  '{"loading": "slow", "damage": "none", "damage_rate": "at_once", "heat": "conduction"}'
```

The answer names every value of the case that the workflow replaces and every value that it adds.
Under `kept` it lists the starting values that it did not apply because the case has other ones, each
with both values. Nothing is written yet; the same command with `--write` changes the file.
`--workflow` with an id takes the place of the answers, for the workflows that no answers lead to.

While more than one workflow is left, `unanswered` names the questions that can still decide between
them. A question that makes no difference any more is not listed. When no workflow is left, the
answer gives the text of the application for that case. The tool does not choose. A workflow that
needs experimental options is refused until you have added `allow_experimental: true`.

Sometimes the case does not fit the one workflow that is left, and the application refuses the
result. `change_first` then names the fields to change with `case_patch` before you try again. Put
changes that need each other in one patch. For example, a TiFFT case with six small strains that
goes to large deformation needs `control: deformation_gradient` and all nine `F_*` components at
once: replace the whole `/loading`.

## A cell or block from parameters

Templates whose id starts with `case.generate.` take parameters and need no example. Three TiFFT
templates build a whole case from a few numbers: the geometry, the fibre direction of
every phase, and six load steps with one strain component each.

| Template | Cell |
|---|---|
| `case.generate.laminate_cell` | Unidirectional plies at given angles |
| `case.generate.woven_cell` | One repeat of a plain, twill 2/2 or satin 5 fabric in a matrix |
| `case.generate.voxel_cell` | A voxel file of yours, with the constants of each phase |

`describe tifft templates case.generate.woven_cell` lists the parameters with their meaning and
defaults. The woven cell needs the optional package
[NW Microgen](https://github.com/NumerixWeave/nw_microgen). For a quasi-isotropic laminate:

```bash
numerixweave-capabilities new tifft case.generate.laminate_cell cases/laminate.yaml --parameters \
  '{"angles_deg": [0, 45, -45, 90], "ply_thickness": 0.125,
    "ply": {"E1": 140, "E2": 10, "G12": 5, "nu12": 0.3, "nu23": 0.4}}'
```

The voxels go to a `.npz` file beside the case, which also records the parameters. Stresses come
out in the unit of the moduli you give. A tow follows the weave in steps: each step is a phase
with one fibre direction, and the answer states the largest difference to the true direction.
Use a finer `voxels_per_tow` and more `directions_per_tow` to see whether a result still moves.
A laminate with an odd `voxels_per_ply` on an even grid gets `nyquist: native` and the `rotated`
scheme in `solver.fft`. The default rule can make it too stiff in shear across the plies, by 2.9 %
for 0/90 with one voxel per ply of the material above.

For TiFEM, `case.generate.block` writes a block of hexahedra with its six faces as node sets
(`xmin` to `zmax`), stretched along one axis. The material is elastic, has power-law plasticity,
or is a stack of unidirectional plies along z (`laminate`), given by the ply constants and the
fibre angles. Each ply is an element set of its own. `hole` puts a round hole along z through
the middle, for open-hole tension or compression. The face `zmin` stays flat, so it is the middle
plane of a symmetric stack. With free sides a block of one material is
in the stress of a bar, so it shows whether a material card does what you expect. The block is
also a start for other boundary conditions, which a patch can set.

## Running a frozen case

`case_freeze` writes a folder `frozen/<name>-<id>/` next to the case. It holds `case.yaml` with
every value spelled out, and `experiment.lock.json` with the hash of the case and of every
input file. The answer contains the command for the run:

```bash
numerixweave-capabilities run cases/frozen/laminate-0123456789ab/experiment.lock.json
```

The command compares these with the lock file, and stops when one of them is not the same:

- the frozen case and every input file, by their hashes;
- the version of the application;
- the configuration that the application makes of the case.

It then shows what will run, with the warnings of the check, and waits until you type `run`. A line
that starts with `Differs` names what has changed without stopping the run: the case file that was
frozen, or the program files of a NumerixWeave package. In a source checkout those files can change
while the version stays the same. The lock file does not cover other Python packages, drivers or the
machine.

For a case with input files that was frozen by a server with `--start-in`, the lock file also names that
folder. The command looks there again, from whatever folder you type it, and shows the folder as
`Start in`. It stops when the folder is gone, or when a file at another place would now be used.

The files are compared once more after your answer. The command works in a terminal only. Results go
to `runs/` next to the lock file. Ctrl-C stops the run.

`TI_BACKEND` selects the device, as for every other run; the command shows it before you
confirm.

## Reading a result

`result_summarize` takes the lock file, the frozen folder or one run folder. It also reads a
run that somebody gave you without its frozen case, and says that nothing vouches for its inputs. It
reads the files that the run wrote and starts nothing. For TiFFT it gives, for every written
step, the volume average of stress and strain, the averages in each phase and the extremes with
their positions.

For TiFEM it gives the range of the displacements with the place of the largest, the volume
averages of stress and strain, also in each element set such as a ply, how far the node sets of the boundary conditions moved, and the
extremes of every field. In a finite-strain formulation TiFEM writes the Green-Lagrange strain
and the Cauchy stress.

For TiPF it gives the fraction and the range of every phase, the share of points in an
interface, and the mean concentrations with their change over the run.

When all phases of a TiFFT case are linear elastic in small strain and the steps hold six
independent strains, it also gives the effective stiffness and the engineering constants along
the grid axes. The generated cells load the case that way.

Read the notes first. They say when a run did not finish or converge, holds values that are not
numbers, or gives a stiffness that is not symmetric. They also say when the configuration in the run
folder is not the frozen one, and when the original case file has changed since the freeze.

## Keep Claude Code from starting runs

An assistant that also has a shell could start a run there. Add this to `.claude/settings.json`
in the folder of your cases. The deny rule covers the plain command. The hook also recognizes it
inside longer command lines and refuses the applications' own command lines. It refuses an edit of the
list of readable folders, and asks you before a shell command that names the list or a Python script
that imports an application.

```json
{
  "permissions": {
    "deny": ["Bash(numerixweave-capabilities run:*)"]
  },
  "hooks": {
    "PreToolUse": [
      {
        "matcher": "Bash|Edit|Write",
        "hooks": [
          {
            "type": "command",
            "command": "/path/to/NumerixWeave/.venv/bin/numerixweave-capabilities guard"
          }
        ]
      }
    ]
  }
}
```

This prevents a run by mistake. It reads the text of a command, so it is no barrier against a
program that hides what it does.

## When something does not work

- **"not in a listed folder":** add the folder to the file named in the message.
- **"The assistant server is not installed":** run
  `uv sync --all-packages --extra server --extra mcp`. A later `uv sync` without the extras removes
  it again.
- **The first answer takes seconds:** each application is loaded once, on its first use. TiFFT
  takes the longest because it loads PyTorch.
- **Many demonstration cases of TiFEM are not ready:** their meshes are generated. Run
  `uv run python tools/gen_all_meshes.py` first. The finding names the command for its mesh.
