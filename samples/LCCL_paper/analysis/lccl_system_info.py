#!/usr/bin/env python3
"""
System and software information for the performance runs (white paper, Table 9 "Systems and software"),
following the reporting recommendations of Hoefler and Belli (SC'15).

Run it on a compute node of the system, ideally from the batch script of a performance run, so that it sees
the node hardware and the job layout:

    srun -N 1 -n 1 python3 tools/lccl_system_info.py --binary ./vlasiator --source . \\
         --reports run*/phiprof_0.txt --latex --json system_info.json

  --binary   the Vlasiator executable: compiler, flags, library commits and the git state of the build are
             read from the version strings compiled into it (no MPI launch needed); its shared libraries
             (ldd) identify the MPI library, HYPRE and the OpenMP runtime
  --vlsv     alternatively or additionally an output file of the run, which carries the same version strings
  --source   the Vlasiator source tree: commit, branch and the local commits on top of the upstream branch
  --upstream the upstream ref for that list (default origin/LCCL)
  --reports  phiprof reports (phiprof_0.txt) of repeated runs of the same case: number of repetitions, median
             and spread of the time per step ("Simulation" time / calls of "Propagate")
  --latex    print the rows of Table 9;  --json FILE  write everything to FILE

Only the Python standard library is used. Every probe is optional: what cannot be found is reported as such.
"""
import argparse
import glob
import json
import os
import platform
import re
import shutil
import statistics
import subprocess
import sys


def run(cmd, timeout=20):
    """Output of a command, or '' if it is not available or fails."""
    try:
        exe = cmd[0] if isinstance(cmd, list) else cmd.split()[0]
        if shutil.which(exe) is None and not os.path.exists(exe):
            return ""
        r = subprocess.run(cmd, shell=isinstance(cmd, str), capture_output=True, text=True, timeout=timeout)
        return (r.stdout or "") + (r.stderr or "")
    except Exception:
        return ""


def read(path):
    try:
        with open(path) as f:
            return f.read()
    except Exception:
        return ""


# ---------------------------------------------------------------------------------------------------- hardware
def cpu_info():
    info = {}
    out = run(["lscpu"])
    for line in out.splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            info[k.strip()] = v.strip()
    res = {
        "model": info.get("Model name") or _cpuinfo_field("model name"),
        "sockets": info.get("Socket(s)"),
        "cores_per_socket": info.get("Core(s) per socket"),
        "threads_per_core": info.get("Thread(s) per core"),
        "numa_nodes": info.get("NUMA node(s)"),
        "max_mhz": info.get("CPU max MHz"),
        "l3_cache": info.get("L3 cache"),
        "logical_cpus": info.get("CPU(s)") or str(os.cpu_count()),
    }
    try:
        res["cores_per_node"] = str(int(res["sockets"])*int(res["cores_per_socket"]))
    except Exception:
        res["cores_per_node"] = None
    mem = re.search(r"MemTotal:\s+(\d+)\s+kB", read("/proc/meminfo"))
    res["memory_GiB"] = f"{int(mem.group(1))/1024**2:.0f}" if mem else None
    return res


def _cpuinfo_field(name):
    m = re.search(rf"^{name}\s*:\s*(.+)$", read("/proc/cpuinfo"), flags=re.M)
    return m.group(1).strip() if m else None


def interconnect_info():
    found = []
    ib = sorted(glob.glob("/sys/class/infiniband/*"))
    for dev in ib:
        name = os.path.basename(dev)
        for port in sorted(glob.glob(os.path.join(dev, "ports", "*"))):
            rate = read(os.path.join(port, "rate")).strip()
            layer = read(os.path.join(port, "link_layer")).strip()
            state = read(os.path.join(port, "state")).strip()
            if rate:
                found.append(f"{name} port {os.path.basename(port)}: {rate} ({layer}, {state})")
    if glob.glob("/sys/class/cxi/*") or glob.glob("/dev/cxi*"):
        found.append("HPE Slingshot (cxi devices present)")
    fi = run(["fi_info", "-l"])
    if fi:
        provs = sorted(set(re.findall(r"^(\w+):", fi, flags=re.M)))
        if provs:
            found.append("libfabric providers: " + ", ".join(provs))
    pci = run("lspci 2>/dev/null | grep -i -E 'infiniband|mellanox|cassini|slingshot|omni-path|ethernet controller'")
    for line in pci.splitlines()[:4]:
        found.append("PCI: " + line.split(":", 2)[-1].strip())
    for var in ("FI_PROVIDER", "UCX_NET_DEVICES", "UCX_TLS", "OMPI_MCA_btl", "OMPI_MCA_pml", "MPICH_OFI_NIC_POLICY"):
        if os.environ.get(var):
            found.append(f"{var}={os.environ[var]}")
    return found


# ---------------------------------------------------------------------------------------------------- software
VERSION_KEYS = ["CMP", "CXXFLAGS", "FLAGS", "INC_MPI", "INC_ZOLTAN", "INC_DCCRG", "INC_FSGRID", "INC_VLSV",
                "INC_HASHINATOR", "INC_PHIPROF"]


def version_strings(path):
    """Compilation info and git log compiled into the binary by generate_version.sh (also stored in VLSV files)."""
    try:
        data = open(path, "rb").read()
    except Exception:
        return {}
    text = data.decode("latin-1")
    res = {}
    # the compilation block of generate_version.sh; searching the whole file can hit "CMP:" elsewhere, e.g. in the
    # git log or diff that the version information also carries
    i = text.find("----------- Compilation")
    block = text[i:i + 20000] if i >= 0 else text
    for key in VERSION_KEYS:
        # a key starts a line of the version text (after a newline or at the start of a string literal); matches in the
        # middle of other text, e.g. in the git status or diff that the version information also carries, are skipped
        pat = rf"(?:^|[\x00\n]){key}:[ ]+([^\n\x00\t]*)"
        m = re.search(pat, block) or re.search(pat, text)   # FLAGS must not match CXXFLAGS
        if m:
            res[key] = m.group(1).strip()
    commits = re.findall(r"commit: ([^\n\x00]*)", text)
    if commits:
        res["library_commits"] = [c.strip() for c in commits[:5]]
    m = re.search(r"date:[ \t]+([^\n\x00]+)", text)
    if m:
        res["build_date"] = m.group(1).strip()
    # the literals of generate_version.sh follow each other in the binary, but not necessarily without gaps
    i = text.find("git log (last 10 commits)")
    if i >= 0:
        m = re.search(r"([0-9a-f]{40}) ([^\n\x00]*)", text[i:i + 8000])
        if m:
            res["git_head"] = m.group(1)
            res["git_head_subject"] = m.group(2).strip()
    i = text.find("git branch ----")
    if i >= 0:
        m = re.search(r"\*\s+([^\n\x00]+)", text[i:i + 4000])
        if m:
            res["git_branch"] = m.group(1).strip()
    res["uncommitted_changes"] = bool(re.search(r"diff --git a/", text))
    # The compilers leave their identification in the .comment section, one string per distinct compiler:
    # the one that built Vlasiator, but also the distribution's system compiler, from the C library's start-up
    # objects (crt1.o, crti.o), e.g. "GCC: (GNU) 11.5.0 20240719 (Red Hat 11.5.0-5)". Entries with a
    # distribution tag are therefore ranked last, and among the others the newest version wins.
    seen = []
    for m in re.finditer(r"GCC: \(([^)\x00]*)\) ([0-9][0-9.]*)([^\x00\n]*)", text):
        vendor = "" if m.group(1).strip() == "GNU" else m.group(1).strip()
        seen.append(("GCC", m.group(2), (vendor + " " + m.group(3)).strip()))
    for m in re.finditer(r"((?:Cray |AMD |Intel\(R\) oneAPI DPC\+\+/C\+\+ Compiler |)clang) version ([0-9][0-9.]*)([^\x00\n]*)", text):
        seen.append((m.group(1), m.group(2), m.group(3).strip()))
    if seen:
        distro = re.compile(r"Red Hat|Ubuntu|Debian|SUSE|Fedora|Rocky|Alma|CentOS|Alpine", re.I)
        vkey = lambda v: tuple(int(x) for x in re.findall(r"\d+", v)[:3])
        ranked = sorted(set(seen), key=lambda e: (distro.search(e[2]) is None, vkey(e[1])), reverse=True)
        res["built_with"] = f"{ranked[0][0]} {ranked[0][1]}"
        res["compilers_seen"] = [f"{n} {v} {extra}".strip() for n, v, extra in ranked]
    return res


def compiler_version(cmp):
    if not cmp:
        return ""
    exe = cmp.split()[0]
    out = run([exe, "--version"]).strip().splitlines()
    first = out[0] if out else ""
    # an MPI wrapper reports the compiler it wraps with --version already; name the wrapper if it is one
    wrapped = run([exe, "-show"]) or run([exe, "--showme"])
    if wrapped.strip():
        return f"{first} (through {exe})"
    return first


def linked_libraries(binary):
    out = run(["ldd", binary]) if binary else ""
    libs = {}
    for line in out.splitlines():
        m = re.match(r"\s*(\S+)\s*=>\s*(\S+)", line)
        if m:
            libs[m.group(1)] = m.group(2)
    pick = lambda pat: {k: v for k, v in libs.items() if re.search(pat, k, re.I)}
    return {"mpi": pick(r"mpi"), "hypre": pick(r"hypre"), "openmp": pick(r"gomp|iomp|omp"),
            "zoltan": pick(r"zoltan"), "papi": pick(r"papi")}


def mpi_version(mpilibs):
    out = run(["mpirun", "--version"]) or run(["mpiexec", "--version"])
    first = out.strip().splitlines()[0] if out.strip() else ""
    for var in ("CRAY_MPICH_VERSION", "CRAY_MPICH_DIR", "I_MPI_ROOT", "MPI_ROOT", "OPENMPI_VERSION"):
        if os.environ.get(var):
            first += f" [{var}={os.environ[var]}]"
    if mpilibs:
        first += " [linked: " + ", ".join(sorted(set(mpilibs.values()))) + "]"
    return first.strip()


def hypre_version(hypre_libs):
    for path in hypre_libs.values():
        root = os.path.dirname(os.path.dirname(os.path.realpath(path)))
        for hdr in glob.glob(os.path.join(root, "include", "**", "HYPRE_config.h"), recursive=True):
            m = re.search(r'HYPRE_RELEASE_VERSION\s+"([^"]+)"', read(hdr))
            if m:
                return m.group(1)
        m = re.search(r"libHYPRE[-_]?([0-9.]+)\.so", os.path.realpath(path))
        if m:
            return m.group(1)
    return ""


def source_info(src, upstream):
    if not src or not os.path.isdir(src):
        return {}
    git = lambda *a: run(["git", "-C", src] + list(a)).strip()
    res = {"commit": git("rev-parse", "HEAD"), "describe": git("describe", "--always", "--dirty"),
           "branch": git("rev-parse", "--abbrev-ref", "HEAD")}
    local = git("log", "--oneline", f"{upstream}..HEAD")
    res["local_commits_on_top_of_" + upstream] = local.splitlines() if local and "fatal" not in local else []
    st = git("status", "--porcelain")
    res["uncommitted_files"] = st.splitlines() if st else []
    return res


def job_info():
    keys = ["SLURM_CLUSTER_NAME", "SLURM_JOB_ID", "SLURM_JOB_NUM_NODES", "SLURM_NTASKS", "SLURM_NTASKS_PER_NODE",
            "SLURM_CPUS_PER_TASK", "SLURM_CPU_BIND", "SLURM_JOB_PARTITION", "OMP_NUM_THREADS", "OMP_PLACES",
            "OMP_PROC_BIND", "PHIPROF_PRINTS"]
    res = {k: os.environ[k] for k in keys if os.environ.get(k)}
    res["hostname"] = platform.node()
    osr = re.search(r'^PRETTY_NAME="?([^"\n]+)', read("/etc/os-release"), flags=re.M)
    res["os"] = osr.group(1) if osr else platform.platform()
    res["kernel"] = platform.release()
    mods = os.environ.get("LOADEDMODULES")
    if mods:
        res["modules"] = mods.split(":")
    return res


def condensed_flags(cxxflags, flags):
    """The flags that matter for performance and numerics: optimisation, target, OpenMP, standard and the
    preprocessor definitions; without include paths, warnings and dependency generation."""
    toks = (cxxflags + " " + flags).split()
    out, skip = [], False
    for i, t in enumerate(toks):
        if skip:
            skip = False
            continue
        if t in ("-isystem", "-I", "-include", "-L"):
            skip = True
            continue
        if t == "-D" and i + 1 < len(toks):
            t = "-D" + toks[i + 1]
            skip = True
        if t.startswith(("-I", "-L", "-W", "-MMD", "-MP", "-MF", "-l")):
            continue
        if t in ("-DOMPI_SKIP_MPICXX", "-DJEMALLOC_NO_DEMANGLE"):
            continue
        if t not in out:
            out.append(t)
    return " ".join(out)


AMD_MARCH = ("znver", "bdver", "btver", "amdfam", "k8", "opteron", "athlon", "barcelona")
INTEL_MARCH = ("haswell", "broadwell", "skylake", "cascadelake", "cooperlake", "icelake", "tigerlake",
               "sapphirerapids", "emeraldrapids", "graniterapids", "alderlake", "raptorlake", "meteorlake",
               "knl", "knm", "sandybridge", "ivybridge", "nehalem", "westmere", "core-avx2", "core-avx-i",
               "cannonlake", "rocketlake", "goldmont", "tremont", "sierraforest", "grandridge")


def march_check(cxxflags, cpu_model):
    """Warn if the binary targets another CPU family than the node it is meant to run on."""
    m = re.search(r"-march=(\S+)", cxxflags or "")
    if not m:
        return ""
    march = m.group(1)
    vendor = re.search(r"^vendor_id\s*:\s*(\S+)", read("/proc/cpuinfo"), flags=re.M)
    vendor = vendor.group(1) if vendor else ""
    target = "AMD" if march.startswith(AMD_MARCH) else "Intel" if march.startswith(INTEL_MARCH) else ""
    host = "AMD" if "AMD" in vendor else "Intel" if "Intel" in vendor else ""
    if target and host and target != host:
        return (f"-march={march} targets {target} CPUs, but this node has {host} CPUs ({cpu_model}): the binary "
                f"may fail with illegal instructions or run below its best; build with a matching -march "
                f"(or -march=native on this system) for the performance runs")
    return ""


# ---------------------------------------------------------------------------------------------------- variability
def time_per_step(report):
    """'Simulation' time / calls of 'Propagate' from the timer table of a phiprof report."""
    sim = prop = None
    for line in read(report).splitlines():
        cells = line.split("|")
        if len(cells) < 8:
            continue
        name = cells[4].strip() if len(cells) > 4 else ""
        try:
            count, t = float(cells[5]), float(cells[6])
        except (ValueError, IndexError):
            continue
        if name == "Simulation" and sim is None:
            sim = t
        elif name == "Propagate" and prop is None:
            prop = count
    return sim/prop if sim and prop else None


def variability(reports):
    vals = [v for v in (time_per_step(r) for r in reports) if v]
    if not vals:
        return {}
    res = {"repetitions": len(vals), "median_s_per_step": statistics.median(vals),
           "min_s_per_step": min(vals), "max_s_per_step": max(vals)}
    if len(vals) > 1:
        res["relative_spread"] = (max(vals) - min(vals))/statistics.median(vals)
        res["coefficient_of_variation"] = statistics.stdev(vals)/statistics.mean(vals)
    return res


# ---------------------------------------------------------------------------------------------------- output
def latex_rows(d):
    c, ic, v, s, var = d["cpu"], d["interconnect"], d["version_strings"], d["source"], d["variability"]
    j = d["job"]
    tex = lambda x: (x or "?").replace("_", r"\_").replace("%", r"\%").replace("&", r"\&").replace("#", r"\#")
    system = j.get("SLURM_CLUSTER_NAME") or j.get("hostname")
    row1 = f"{system}, {c.get('model')}, {c.get('cores_per_node')} cores ({c.get('sockets')} sockets), {c.get('memory_GiB')} GiB"
    row2 = "; ".join(ic[:2]) if ic else "?"
    row3 = f"{d['compiler'] or '?'}; {d.get('flags_condensed', '')}".strip()
    row4 = re.sub(r" \[linked: [^\]]*\]", "", d["mpi"] or "") or "?"
    commit = s.get("describe") or v.get("git_head", "?")
    loc = [k for k in s if k.startswith("local_commits")]
    extra = f" + {len(s[loc[0]])} local commits" if loc and s[loc[0]] else ""
    dirty = " (uncommitted changes)" if (s.get("uncommitted_files") or v.get("uncommitted_changes")) else ""
    row5 = f"{commit}{extra}{dirty}"
    if var:
        row6 = (f"{var['repetitions']} repetitions; median {var['median_s_per_step']:.4g} s per step, "
                f"range {var['min_s_per_step']:.4g}--{var['max_s_per_step']:.4g} s")
        if "coefficient_of_variation" in var:
            row6 += f", CV {100*var['coefficient_of_variation']:.1f}\\,\\%"
    else:
        row6 = "?"
    rows = [("System, CPU, cores per node", row1), ("Interconnect", row2), ("Compiler and flags", row3),
            ("MPI library", row4), ("Vlasiator commit", row5), ("Repetitions and variability measure", row6)]
    return "\n".join(f"{k} & {tex(r) if k != 'Repetitions and variability measure' else r.replace('_', '')} \\\\"
                     for k, r in rows)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--binary", help="the Vlasiator executable")
    p.add_argument("--vlsv", help="an output file of the run (carries the version strings too)")
    p.add_argument("--source", help="the Vlasiator source tree")
    p.add_argument("--upstream", default="origin/LCCL")
    p.add_argument("--reports", nargs="*", default=[], help="phiprof reports of repeated runs")
    p.add_argument("--latex", action="store_true")
    p.add_argument("--json")
    a = p.parse_args()

    vs = {}
    for path in (a.binary, a.vlsv):
        if path:
            for k, val in version_strings(path).items():
                vs.setdefault(k, val)
    libs = linked_libraries(a.binary)
    d = {
        "job": job_info(),
        "cpu": cpu_info(),
        "interconnect": interconnect_info(),
        "version_strings": vs,
        "compiler": vs.get("built_with") or compiler_version(vs.get("CMP", "")),
        "compiler_command": compiler_version(vs.get("CMP", "")),
        "flags_condensed": condensed_flags(vs.get("CXXFLAGS", ""), vs.get("FLAGS", "")),
        "linked_libraries": libs,
        "mpi": mpi_version(libs["mpi"]),
        "hypre_version": hypre_version(libs["hypre"]),
        "source": source_info(a.source, a.upstream),
        "variability": variability(a.reports),
    }
    # The hardware is that of the node this script runs on; with only --vlsv (output read elsewhere) the -march check
    # would compare the build with the wrong machine, so it needs --binary, i.e. the executable on its own system.
    d["warnings"] = [w for w in [march_check(vs.get("CXXFLAGS", ""), d["cpu"].get("model"))] if w] if a.binary else []
    if len(vs.get("compilers_seen", [])) > 1:
        d["warnings"].append("several compilers left their mark in the binary: " + "; ".join(vs["compilers_seen"]) +
                             f". Taken as the one that built Vlasiator: {vs['built_with']} (the newest without a "
                             "distribution tag); check against the compiler module used for the build")
    print(json.dumps(d, indent=2))
    for w in d["warnings"]:
        print("WARNING: " + w, file=sys.stderr)
    if a.latex:
        print("\n% rows of Table 9 (tab:systems)")
        print(latex_rows(d))
    if a.json:
        with open(a.json, "w") as f:
            json.dump(d, f, indent=2)
        print(f"\nwrote {a.json}", file=sys.stderr)


if __name__ == "__main__":
    main()
