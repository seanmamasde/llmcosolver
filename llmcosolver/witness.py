"""Export checked geometry independently of search reports and tree archives."""

from pathlib import Path

import numpy as np

from .search_trace import private_file


def check_destination(parser, path, report):
    if path.suffix != '.npz' or path.exists() or path.is_symlink():
        parser.error('witness output requires a new .npz path')
    if report and path.resolve() == report.resolve():
        parser.error('witness and JSON report must have distinct paths')


def _write_npz(path, arrays):
    """Write a complete integer archive without replacing an existing file."""
    if Path(path).suffix != '.npz':
        raise ValueError('witness filename must end in .npz')
    if not arrays or any(np.asarray(value).dtype.kind not in 'iu' for value in arrays.values()):
        raise ValueError('witness arrays must contain only integers')
    with private_file(path, replace=False) as stream:
        np.savez_compressed(stream, **arrays)
        stream.seek(0)
        with np.load(stream, allow_pickle=False) as saved:
            if set(saved.files) != set(arrays) or any(
                    not np.array_equal(saved[k], v) for k, v in arrays.items()):
                raise ValueError('witness did not round-trip')


def export_witness(path, problem, solution, *, expected_size=None):
    """Export the best complete solution. No search or model metadata is copied."""
    from extremal.certificates import coordinate_arrays

    _write_npz(path, coordinate_arrays(problem, solution, expected_size=expected_size))


def repack_witness(source, path):
    """Repack an existing integer certificate. This does not prove its geometry."""
    with np.load(source, allow_pickle=False) as z:
        fields = set(z.files)
        if len(fields) != len(z.files):
            raise ValueError('duplicate array names')
        if 'local' in fields:
            required = {'dimension', 'count', 'local', 'transforms', 'selected', 'a', 'b', 'w',
                        'r', 'n', 'lines', 'pure', 'reserved', 'retired'}
            for family in ('minuscule', 'tetrahedral', 'cube', 'weighted'):
                if family + '_head' in fields:
                    required.update(family + suffix for suffix in ('_head', '_z', '_b'))
                    if family + '_a' in fields:
                        required.add(family + '_a')
            if fields != required:
                raise ValueError('unexpected shell certificate fields')
        elif fields not in (
            {'dimension', 'metric', 'points'},
            {'dimension', 'a', 'b', 'r'},
            {'dimension', 'cosine_denominator', 'metric', 'points', 'equations'},
            {'dimension', 'cosine_denominator', 'phase_bits', 'body', 'pure_signs'},
            {'gram', 'action', 'representatives'},
            {'dimension', 'count', 'owners', 'labels', 'tail_lines', 'tail_metric'},
        ):
            raise ValueError('unexpected witness fields')
        arrays = {k: z[k] for k in z.files}
    if 'points' in arrays and arrays['points'].ndim != 2:
        from extremal.certificates import integer_coordinates

        integer_coordinates(arrays)
    if 'local' in arrays:
        from extremal.certificates import compact_shell

        compact_shell(arrays)
    _write_npz(path, arrays)


def export_result(document, path, *, problem=None, dimension=None, pool=None):
    """Accept a saved coordinate result, CLI summary or geometry inference report."""
    from extremal import get_problem

    if not isinstance(document, dict):
        raise TypeError('expected a result object')
    row = document.get('summary', document)
    case = document.get('case', {})
    if not isinstance(row, dict) or not isinstance(case, dict) or not isinstance(case.get('root', {}), dict):
        raise TypeError('invalid result or case')
    root = case.get('root', {})
    parameters = dict(document.get('parameters', root.get('parameters', {})))
    if problem and document.get('problem', problem) != problem:
        raise ValueError('problem differs from result')
    problem = problem or document.get('problem')
    if pool is not None:
        if parameters and parameters != pool['parameters']:
            raise ValueError('pool parameters differ from result')
        parameters = pool['parameters']
        if problem and problem != pool['problem']:
            raise ValueError('pool problem differs from result')
        problem = pool['problem']
    if 'witness' in row:
        solution, size = row['witness'], row['best']
    else:
        solution = row['solution']
        size = row.get('best_objective', row.get('best_size', row.get('objective')))
    if type(size) is not int or size < 1:
        raise ValueError('invalid recorded objective')
    data = solution if isinstance(solution, dict) else {}
    if 'patch' in data:
        raise ValueError('a patch needs its full exterior. Export during exchange inference')
    if not problem and ('alpha' in parameters or 'seidel' in data):
        problem = 'equiangular_lines'
    if not problem and {'gram', 'signed_layers', 'vectors_qsqrt'} & data.keys():
        problem = 'kissing_number'
    if problem not in ('equiangular_lines', 'kissing_number'):
        raise ValueError('specify the geometry problem or the original pool')
    for source in (parameters, root, case, document):
        if 'dimension' in source:
            if dimension is not None and dimension != source['dimension']:
                raise ValueError('dimension differs from result')
            dimension = source['dimension']
    if dimension is None:
        raise ValueError('supply the original dimension or pool')
    if (not data or 'vectors' in data) and not parameters:
        raise ValueError('raw coordinate summaries require the original pool to preserve the metric')
    parameters = {**parameters, 'dimension': dimension}
    if problem == 'equiangular_lines' and 'angle' in row:
        if 'alpha' in parameters and parameters['alpha'] != row['angle']:
            raise ValueError('angle differs from result')
        parameters['alpha'] = row['angle']
    export_witness(path, get_problem(problem, **parameters), solution, expected_size=size)
