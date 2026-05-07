import os

def _append_suffix(path: str, suffix: str) -> str:
    root, ext = os.path.splitext(path)
    if root.endswith(suffix):
        return path
    return f"{root}{suffix}{ext}"

def resolve_variant_paths(cfg):
    """Mutate cfg.paths so optional UMLS KG artifacts get separate filenames."""
    if getattr(cfg, "_variant_paths_resolved", False):
        return cfg
    if getattr(cfg.kg, "use_umls", False):
        cfg.paths.kg_file = _append_suffix(cfg.paths.kg_file, "-umls")
        cfg.paths.index_file = _append_suffix(cfg.paths.index_file, "-umls")
    cfg._variant_paths_resolved = True
    return cfg
