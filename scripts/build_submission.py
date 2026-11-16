"""Export the exact repository agent/RAG as flat Python modules for the platform."""
import argparse
import ast
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[1]
MODULES = {
    'legal_types': 'legal_types',
    'submission.solution': 'solution',
    'agent': 'agent',
    'agent.checkpoints': 'agent_checkpoints',
    'agent.config': 'agent_config',
    'agent.context': 'agent_context',
    'agent.citations': 'agent_citations',
    'agent.dates': 'agent_dates',
    'agent.factory': 'agent_factory',
    'agent.llm_client': 'agent_llm_client',
    'agent.mock': 'agent_mock',
    'agent.policy': 'agent_policy',
    'agent.service': 'agent_service',
    'rag': 'rag',
    'rag.contracts': 'rag_contracts',
    'rag.config': 'rag_config',
    'rag.ingestion': 'rag_ingestion',
    'rag.index': 'rag_index',
    'rag.clients': 'rag_clients',
    'rag.retrieval': 'rag_retrieval',
    'rag.context': 'rag_context',
    'rag.service': 'rag_service',
    'rag.factory': 'rag_retriever',
}


class FlatImports(ast.NodeTransformer):
    def __init__(self, module, is_package):
        self.package = module if is_package else module.rpartition('.')[0]

    def visit_ImportFrom(self, node):
        module = node.module or ''
        if node.level:
            parts = self.package.split('.')
            if node.level > len(parts):
                raise ValueError('Relative import escapes export package')
            module = '.'.join(parts[:len(parts) - node.level + 1] + ([module] if module else []))
        if module in MODULES:
            return ast.copy_location(ast.ImportFrom(module=MODULES[module], names=node.names, level=0), node)
        if node.level or module.startswith(('agent.', 'rag.')):
            raise ValueError('Unmapped export import: ' + module)
        return node

    def visit_Import(self, node):
        for alias in node.names:
            if alias.name in MODULES and MODULES[alias.name] != alias.name:
                if '.' in alias.name and alias.asname is None:
                    raise ValueError('Qualified imports require explicit export handling')
                alias.name = MODULES[alias.name]
        return node

    def visit_BinOp(self, node):
        # The existing factory inspects this module dynamically to reject local mocks.
        if (isinstance(node.left, ast.Name) and node.left.id == '__package__'
                and isinstance(node.op, ast.Add) and isinstance(node.right, ast.Constant)
                and node.right.value == '.mock' and self.package == 'agent'):
            return ast.copy_location(ast.Constant('agent_mock'), node)
        return self.generic_visit(node)


def export_source(module):
    base = ROOT / ('backend' if module.split('.')[0] in ('agent', 'rag') else '')
    source = base.joinpath(*module.split('.')).with_suffix('.py')
    is_package = not source.is_file()
    if is_package:
        source = base.joinpath(*module.split('.'), '__init__.py')
    if module == 'legal_types':
        return source.read_bytes()
    tree = FlatImports(module, is_package).visit(ast.parse(source.read_text(encoding='utf-8')))
    return (ast.unparse(ast.fix_missing_locations(tree)) + '\n').encode()


def build_submission(output):
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    artifacts = {target + '.py': export_source(module) for module, target in MODULES.items()}
    artifacts['requirements.txt'] = (ROOT / 'submission/requirements.txt').read_bytes()
    # No environment files, credentials, local corpus or evaluation fixtures are exported.
    temporary = output.with_suffix(output.suffix + '.tmp')
    try:
        with ZipFile(temporary, 'w', compression=ZIP_DEFLATED) as archive:
            for name, content in sorted(artifacts.items()):
                info = ZipInfo(name, date_time=(2026, 1, 1, 0, 0, 0))
                info.compress_type = ZIP_DEFLATED
                archive.writestr(info, content)
        temporary.replace(output)
    finally:
        if temporary.exists():
            temporary.unlink()
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('dist/submission.zip'))
    args = parser.parse_args()
    print(build_submission(args.output))


if __name__ == '__main__':
    main()
