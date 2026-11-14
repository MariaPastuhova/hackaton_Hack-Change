"""Validate Compose's actual resolved source mount without contacting a daemon."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


@unittest.skipUnless(shutil.which('docker'), 'Docker Compose is not installed')
class RagDockerConfigTests(unittest.TestCase):
    def test_default_and_custom_archives_are_mounted_readonly_at_the_resolved_kb_path(self):
        root = Path(__file__).resolve().parents[1]
        version = subprocess.run(['docker', 'compose', 'version'], capture_output=True, timeout=10)
        if version.returncode:
            self.skipTest('Docker Compose is not installed')
        with tempfile.TemporaryDirectory() as tmp:
            project = Path(tmp)
            (project / 'materials').mkdir()
            (project / 'materials/knowledge-base.zip').touch()
            # Host settings must never leak into the container's KB resolution.
            (project / '.env').write_text('DATA_DIR=host-data\nRAG_KB_PATH=host-only.zip\n')
            for custom in (None, 'custom-kb.zip'):
                env = dict(os.environ)
                env.pop('RAG_KB_HOST_PATH', None)
                if custom:
                    (project / custom).touch()
                    env['RAG_KB_HOST_PATH'] = custom
                result = subprocess.run(['docker', 'compose', '--project-directory', str(project),
                    '--env-file', str(project / '.env'), '-f', str(root / 'docker-compose.yaml'),
                    'config', '--format', 'json'], env=env, capture_output=True, text=True, timeout=10)
                self.assertEqual(result.returncode, 0, result.stderr)
                backend = json.loads(result.stdout)['services']['backend']
                self.assertEqual(backend['environment']['DATA_DIR'], '/data')
                kb = backend['environment']['RAG_KB_PATH']
                self.assertEqual(kb, '/data/knowledge-base.zip')
                mount, = [m for m in backend['volumes'] if m['target'] == kb]
                self.assertTrue(mount['read_only'])
                self.assertFalse(mount['bind'].get('create_host_path', False))
                self.assertEqual(Path(mount['source']), project / (custom or 'materials/knowledge-base.zip'))
