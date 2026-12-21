"""Limpeza conservadora de results do projeto Kidney (somente biblioteca padrao)."""
import argparse
import csv
import hashlib
import json
import os
import re
import shutil
import stat
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile


SEEDS = (42, 123, 2026)
G6B_FILES = {"metrics.csv", "recovery.csv", "calibration.csv", "thresholds.json", "calibration_folds.csv"}
IMAGES = {".png", ".jpg", ".jpeg", ".webp"}


def linked(p):
    s = p.lstat()
    return stat.S_ISLNK(s.st_mode) or bool(getattr(s, "st_file_attributes", 0) & 0x400)


def safe(root, p):
    """Never follow symlinks or Windows reparse points/junctions."""
    rel = p.relative_to(root)
    current = root
    for part in (None, *rel.parts):
        if part is not None:
            current = current / part
        if linked(current):
            raise ValueError(f"Link/junction protegido: {current}")
    return p


def regular(root, p):
    safe(root, p)
    s = p.lstat()
    if not stat.S_ISREG(s.st_mode):
        raise ValueError(f"Nao e arquivo regular: {p}")
    return s


def digest(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def metadata(root, p):
    regular(root, p)
    return json.loads(p.read_text(encoding="utf-8-sig"))


def verify(root, p, expected):
    regular(root, p)
    if not isinstance(expected, str) or not re.fullmatch(r"[0-9a-f]{64}", expected) or digest(p) != expected:
        raise ValueError(f"SHA256 invalido: {p}")


def history(root, p):
    regular(root, p)
    with p.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError(f"Historico vazio: {p}")
    return [int(r["epoch"]) for r in rows]


def walk(root, folder):
    safe(root, folder)
    def fail(error):
        raise error
    for current, dirs, files in os.walk(folder, followlinks=False, onerror=fail):
        base = Path(current)
        dirs[:] = [n for n in dirs if not linked(base / n)]
        for name in files:
            p = base / name
            if not linked(p) and stat.S_ISREG(p.lstat().st_mode):
                yield p


def subdirs(root, folder):
    if not folder.exists():
        return []
    safe(root, folder)
    return sorted(p for p in folder.iterdir() if not linked(p) and p.is_dir())


def signature(s):
    return (s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_nlink)


@dataclass(frozen=True)
class Action:
    path: Path
    kind: str
    stamp: tuple

    @property
    def size(self):
        return self.stamp[2]


def plan(root, visuals=False, archive=False):
    actions, notes = [], []

    def add(p, kind):
        if not p.exists():
            return
        s = regular(root, p)
        if s.st_nlink != 1:
            notes.append(f"Preservado (hardlink): {p.relative_to(root)}")
            return
        actions.append(Action(p, kind, signature(s)))

    def pictures(run):
        if visuals:
            for name in ("previews", "edits"):
                folder = run / name
                if folder.exists():
                    for p in walk(root, folder):
                        if p.suffix.lower() in IMAGES:
                            add(p, "visual")

    def check_run(run, callback):
        start = len(actions)
        try:
            callback(run)
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as e:
            del actions[start:]
            notes.append(f"Preservado {run.relative_to(root)}: {e}")

    def g6(run):
        complete = metadata(root, run / "complete.json")
        verify(root, run / "metrics.csv", complete["metrics_sha256"])
        protocol = metadata(root, run / "protocol.json")
        stage, seed = run.name.rsplit("_s", 1)
        if protocol["stage"] != stage or protocol["seed"] != int(seed):
            raise ValueError("Protocolo incompativel")
        if stage in ("both", "g6"):
            summary = metadata(root, run / "recovery_summary.json")
            verify(root, run / "recovery_best.pth", summary["sha256"])
            epochs = history(root, run / "recovery_history.csv")
            if epochs != list(range(1, int(summary["epochs_run"]) + 1)) or summary["epoch"] not in epochs:
                raise ValueError("Historico de recuperacao incompleto")
            regular(root, run / "recovery.csv")
            if metadata(root, run / "recovery_protocol.json") != protocol:
                raise ValueError("Protocolo de recuperacao diferente")
            add(run / "resume.pth", "resume G6")
        pictures(run)

    def g6b(run):
        complete = metadata(root, run / "complete.json")["sha256"]
        if set(complete) != G6B_FILES:
            raise ValueError("Manifesto de conclusao incompleto")
        for name, sha in complete.items():
            verify(root, run / name, sha)
        protocol = metadata(root, run / "protocol.json")
        folds = protocol["fold_ids"]
        epochs = int(protocol["epochs"])
        if protocol["seed"] != int(run.name[1:]) or len(set(folds)) < 2 or any(type(f) is not int or f < 0 for f in folds):
            raise ValueError("Protocolo de folds incompativel")
        candidates = []
        for fold in folds:
            folder = run / f"fold_{fold}"
            meta = metadata(root, folder / "protocol.json")
            summary = metadata(root, folder / "summary.json")
            if (meta["parent_sha256"] != digest(run / "protocol.json") or meta["fold"] != fold
                    or meta["seed"] != protocol["seed"] or meta["epochs"] != epochs or summary["epochs"] != epochs):
                raise ValueError("Fold incompleto ou protocolo diferente")
            verify(root, folder / "final.pth", summary["sha256"])
            if history(root, folder / "history.csv") != list(range(1, epochs + 1)):
                raise ValueError("Historico do fold incompleto")
            candidates.append(folder / "resume.pth")
        for p in candidates:
            add(p, "resume G6b")
        pictures(run)

    def trained(run):
        summary = metadata(root, run / "summary.json")
        metadata(root, run / "protocol.json")
        verify(root, run / "best.pth", summary["sha256"])
        epochs = history(root, run / "history.csv")
        chosen = int(summary["epoch"])
        if chosen not in epochs:
            raise ValueError("Epoca selecionada ausente")
        regular(root, run / f"val_{chosen}.csv")
        if archive:
            for p in sorted(run.glob("epoch_*.pth")):
                m = re.fullmatch(r"epoch_(\d+)\.pth", p.name)
                if m and int(m[1]) in epochs:
                    add(p, "arquivar epocas")
        pictures(run)

    for run in subdirs(root, root / "family_g_04"):
        if re.fullmatch(r"(?:both|g5|g6)_s(?:42|123|2026)", run.name):
            check_run(run, g6)
    for run in subdirs(root, root / "family_g_05"):
        if run.name in {f"s{s}" for s in SEEDS}:
            check_run(run, g6b)
    if visuals or archive:
        patterns = {"family_f_01": r"F(?:[0-6]|2b)", "f7_f10_01": r"F(?:7|8|9|10)_s(?:42|123|2026)",
                    "f11_f14_01": r"F(?:5|11|12|13|14)_s(?:42|123|2026)",
                    "family_g_01": r"G3_F[58]_a[0-9.]+_s(?:42|123|2026)",
                    "family_g_03": r"G(?:3b|4)_F[58]_k\d+_(?:deform|affine)_a[0-9.]+_s(?:42|123|2026)"}
        for group, pattern in patterns.items():
            for run in subdirs(root, root / group):
                if re.fullmatch(pattern, run.name):
                    check_run(run, trained)
        for run in subdirs(root, root):
            if re.fullmatch(r"distill_native_\d+", run.name):
                check_run(run, trained)
    return sorted(set(actions), key=lambda a: str(a.path)), notes


def gib(n):
    return f"{n / 1024**3:,.3f} GiB ({n / 1024**2:,.1f} MiB)"


def inventory(root):
    totals = defaultdict(int)
    for p in walk(root, root):
        totals[p.relative_to(root).parts[0]] += p.stat().st_size
    print("\nMaiores pastas/arquivos de results (tamanho logico):")
    for name, size in sorted(totals.items(), key=lambda z: -z[1]):
        print(f"  {gib(size):>32}  {name}")
    print("Total:", gib(sum(totals.values())))


def archive_file(root, dest, action):
    src = action.path
    target = dest / src.relative_to(root)
    # Check existing ancestors before mkdir, including reparse points.
    current = dest
    safe(dest, dest)
    for part in src.relative_to(root).parts[:-1]:
        current = current / part
        if current.exists() or current.is_symlink():
            safe(dest, current)
        else:
            current.mkdir()
    sha = digest(src)
    if target.exists() or target.is_symlink():
        verify(dest, target, sha)
    else:
        tmp = None
        try:
            with NamedTemporaryFile(dir=target.parent, prefix=".archive_", delete=False) as f:
                tmp = Path(f.name)
                with src.open("rb") as s:
                    shutil.copyfileobj(s, f, 1024 * 1024)
                f.flush()
                os.fsync(f.fileno())
            verify(dest, tmp, sha)
            # Do not overwrite an existing backup.
            if target.exists() or target.is_symlink():
                verify(dest, target, sha)
            else:
                if os.name == "nt":
                    os.rename(tmp, target)  # Windows refuses an existing target.
                else:
                    os.link(tmp, target)  # Atomic no-clobber publication.
            verify(dest, target, sha)
        finally:
            if tmp is not None:
                tmp.unlink(missing_ok=True)
    if signature(regular(root, src)) != action.stamp or digest(src) != sha:
        raise ValueError(f"Origem mudou durante a copia: {src}")
    src.unlink()


def apply(root, actions, dest):
    freed = 0
    for a in actions:
        if signature(regular(root, a.path)) != a.stamp:
            raise ValueError(f"Arquivo mudou; limpeza interrompida: {a.path}")
        if a.kind == "arquivar epocas":
            archive_file(root, dest, a)
        else:
            a.path.unlink()
        freed += a.size
        print(f"{a.kind}: {a.path.relative_to(root)} ({gib(a.size)})", flush=True)
    return freed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    default = Path(__file__).resolve().parent
    if default.name == "scripts":
        default = default.parent
    parser.add_argument("--results", type=Path, default=default / "results")
    parser.add_argument("--aplicar", action="store_true", help="Executa apos confirmacao interativa.")
    parser.add_argument("--listar", action="store_true", help="Mostra cada arquivo candidato, inclusive na simulacao.")
    parser.add_argument("--visuais", action="store_true", help="Inclui previews/edits de experimentos concluidos; nunca masks.")
    parser.add_argument("--arquivar-epocas", type=Path, metavar="PASTA_EM_OUTRO_DISCO", help="Copia epoch_*.pth com SHA256 e remove a origem; mantem best.pth.")
    args = parser.parse_args()
    root = args.results.absolute()
    if not root.is_dir() or linked(root) or root.name.lower() != "results":
        parser.error("Informe a pasta results real do Kidney, sem links.")
    if any(linked(p) for p in root.parents if p.exists()):
        parser.error("A pasta results possui um ancestral que e link/junction.")
    root = root.resolve()
    dest = args.arquivar_epocas.absolute() if args.arquivar_epocas else None
    if dest is not None:
        # Resolve only after rejecting links in existing destination ancestors.
        for p in (dest, *dest.parents):
            if (p.exists() or p.is_symlink()) and linked(p):
                parser.error(f"Destino com link/junction: {p}")
        dest = dest.resolve()
        if dest == root or root in dest.parents or dest in root.parents:
            parser.error("Destino do arquivo deve ficar fora de results, sem sobreposicao.")
    inventory(root)
    actions, notes = plan(root, args.visuais, dest is not None)
    totals = defaultdict(lambda: [0, 0])
    groups = defaultdict(int)
    for a in actions:
        totals[a.kind][0] += 1
        totals[a.kind][1] += a.size
        groups[a.path.relative_to(root).parts[0]] += a.size
    print("\nPlano (nenhuma exclusao ate confirmar):")
    for kind, (count, size) in sorted(totals.items()):
        print(f"  {kind}: {count} arquivo(s), {gib(size)}")
    for name, size in sorted(groups.items(), key=lambda z: -z[1]):
        print(f"    {name}: {gib(size)}")
    if args.listar:
        for a in actions:
            print(f"    [{a.kind}] {a.path.relative_to(root)} ({gib(a.size)})")
    for note in notes:
        print("  AVISO:", note)
    total = sum(a.size for a in actions)
    print("Potencial de liberacao:", gib(total))
    if not args.aplicar or not actions:
        print("Simulacao: nada foi apagado. Use --aplicar para executar.")
        return
    print("\nEncerre todos os treinamentos e processos que usam results antes de continuar.")
    if dest is not None:
        existing = next((p for p in (dest, *dest.parents) if p.exists()), None)
        if existing is None or not existing.is_dir() or existing.stat().st_dev == root.stat().st_dev:
            parser.error("O destino de arquivamento deve estar em outro volume/disco.")
        needed = sum(a.size for a in actions if a.kind == "arquivar epocas")
        if shutil.disk_usage(existing).free < needed:
            parser.error("Espaco insuficiente no disco de arquivo.")
        print("Destino de epocas:", dest)
        print("Relatorios antigos podem exigir a restauracao das epocas arquivadas.")
    if args.visuais:
        print("Previews/edits selecionados serao apagados; preserve seus exemplos do artigo.")
    if input("Digite LIMPAR para confirmar: ").strip() != "LIMPAR":
        print("Cancelado. Nada foi apagado.")
        return
    fresh, _ = plan(root, args.visuais, dest is not None)
    if fresh != actions:
        raise SystemExit("Plano mudou. Nada foi apagado; execute novamente.")
    if dest is not None:
        dest.mkdir(parents=True, exist_ok=True)
    print("Liberado (tamanho logico):", gib(apply(root, actions, dest)))


if __name__ == "__main__":
    main()
