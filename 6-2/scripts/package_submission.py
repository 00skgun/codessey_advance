"""Package source, explanations and measured results, excluding downloaded weights/data."""
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

ROOT = Path(__file__).resolve().parents[1]
output = ROOT / 'output'
output.mkdir(exist_ok=True)
files = [ROOT / '.gitignore', ROOT / 'README.md', ROOT / 'requirements.txt']
for folder in ['src', 'tests', 'scripts', 'docs', 'data', 'artifacts']:
    for path in (ROOT / folder).rglob('*'):
        if path.is_file() and not any(part in {'__pycache__', 'raw', 'cache', 'checkpoints'}
                                      for part in path.relative_to(ROOT).parts):
            files.append(path)
manifest = {str(path.relative_to(ROOT)).replace('\\', '/'): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(files)}
with ZipFile(output / 'ai_advanced_assignment.zip', 'w', ZIP_DEFLATED) as archive:
    for path in sorted(files):
        archive.write(path, str(path.relative_to(ROOT)))
    archive.writestr('submission_manifest.json', json.dumps(manifest, indent=2))
with ZipFile(output / 'ai_advanced_assignment.zip') as archive:
    assert archive.testzip() is None
    assert 'README.md' in archive.namelist()
print(f'Packaged {len(files)} files: {output / "ai_advanced_assignment.zip"}')
