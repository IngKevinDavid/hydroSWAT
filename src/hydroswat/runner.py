"""
SWAT model execution module.

Handles setup, execution, and management of SWAT model runs.
"""

import os
import sys
import shutil
import subprocess
import platform
from pathlib import Path


def setup_swat(project_dir, output_dir=None):
    """
    Set up SWAT model for execution.

    Parameters
    ----------
    project_dir : str or Path
        Path to the SWAT project directory.
    output_dir : str or Path, optional
        Path for output directory. If None, uses project_dir/TxtInOut.

    Returns
    -------
    dict
        Dictionary with setup information:
        - 'project_dir': validated project path
        - 'output_dir': output directory path
        - 'exe_path': path to SWAT executable (if found)
        - 'valid': whether setup is valid
    """
    project_dir = Path(project_dir)

    if not project_dir.exists():
        raise FileNotFoundError(f"Project directory not found: {project_dir}")

    if output_dir is None:
        output_dir = project_dir / 'TxtInOut'
        if not output_dir.exists():
            output_dir = project_dir
    else:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

    exe_name = 'swat.exe' if platform.system() == 'Windows' else 'swat'
    exe_path = project_dir / exe_name
    if not exe_path.exists():
        exe_path = output_dir / exe_name

    result = {
        'project_dir': project_dir,
        'output_dir': output_dir,
        'exe_path': exe_path if exe_path.exists() else None,
        'valid': True,
    }

    return result


def run_swat_exe(exe_path, working_dir=None, timeout=None):
    """
    Run the SWAT executable.

    Parameters
    ----------
    exe_path : str or Path
        Path to the SWAT executable.
    working_dir : str or Path, optional
        Working directory for execution. If None, uses exe parent.
    timeout : int, optional
        Maximum execution time in seconds.

    Returns
    -------
    subprocess.CompletedProcess
        Result of the subprocess execution.
    """
    exe_path = Path(exe_path)

    if not exe_path.exists():
        raise FileNotFoundError(f"SWAT executable not found: {exe_path}")

    if working_dir is None:
        working_dir = exe_path.parent
    else:
        working_dir = Path(working_dir)

    if platform.system() == 'Windows':
        creation_flags = subprocess.CREATE_NO_WINDOW
    else:
        creation_flags = 0

    result = subprocess.run(
        [str(exe_path)],
        cwd=str(working_dir),
        capture_output=True,
        text=True,
        timeout=timeout,
        creationflags=creation_flags,
    )

    return result


def run_swat(project_dir, param_updates=None, copy_dir=True,
             output_dir=None, timeout=None, verbose=True):
    """
    Run SWAT model with optional parameter updates.

    Parameters
    ----------
    project_dir : str or Path
        Path to the SWAT project directory.
    param_updates : dict, optional
        Dictionary of parameter updates to apply before running.
        Format: {param_name: (change_type, value)}
    copy_dir : bool
        If True, creates a temporary copy of the project for the run.
    output_dir : str or Path, optional
        Custom output directory.
    timeout : int, optional
        Maximum execution time in seconds.
    verbose : bool
        Whether to print execution information.

    Returns
    -------
    dict
        Dictionary with execution results:
        - 'returncode': exit code
        - 'stdout': standard output
        - 'stderr': standard error
        - 'output_dir': path to output directory
        - 'project_dir': path to project used
        - 'success': whether execution was successful
    """
    project_dir = Path(project_dir)

    if copy_dir and param_updates is not None:
        import tempfile
        run_dir = Path(tempfile.mkdtemp(prefix='swat_run_'))
        for item in project_dir.iterdir():
            dest = run_dir / item.name
            if item.is_dir():
                shutil.copytree(item, dest, dirs_exist_ok=True)
            else:
                shutil.copy2(item, dest)
    else:
        run_dir = project_dir

    if param_updates is not None:
        from hydroswat.parameters import apply_parameters
        changes = []
        for param_name, (method, value) in param_updates.items():
            changes.append({
                'parameter': param_name,
                'component': 'hru',
                'value': value,
                'method': method,
            })
        apply_parameters(run_dir, changes, output_dir=None)

    if output_dir is None:
        output_dir = run_dir / 'TxtInOut'
        if not output_dir.exists():
            output_dir = run_dir
    else:
        output_dir = Path(output_dir)

    setup = setup_swat(run_dir, output_dir)

    if setup['exe_path'] is None:
        raise FileNotFoundError(
            f"SWAT executable not found in {run_dir}. "
            "Provide the path or place 'swat.exe' in the project directory."
        )

    if verbose:
        print(f"Running SWAT in: {run_dir}")

    result = run_swat_exe(setup['exe_path'], working_dir=run_dir, timeout=timeout)

    return {
        'returncode': result.returncode,
        'stdout': result.stdout,
        'stderr': result.stderr,
        'output_dir': output_dir,
        'project_dir': run_dir,
        'success': result.returncode == 0,
    }
