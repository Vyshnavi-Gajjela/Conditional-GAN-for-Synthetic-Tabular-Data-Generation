import sys
import time
import subprocess
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent


def run_step(step_name, script_path):

    print(f'{step_name}', flush=True)

    script = PROJECT_ROOT / script_path

    if not script.is_file():
        raise FileNotFoundError(f'Script not found: {script}')

    start_time = time.perf_counter()

    try:
        subprocess.run(
            [sys.executable, '-u', str(script)],
            cwd=PROJECT_ROOT,
            check=True
        )

    except subprocess.CalledProcessError as error:
        raise RuntimeError(
            f'{step_name} failed with exit code {error.returncode}'
        ) from error

    execution_time = time.perf_counter() - start_time

    print(f'\n{step_name} completed successfully')
    print(f'Execution Time: {execution_time:.2f} seconds\n')


def main():

    pipeline_start_time = time.perf_counter()

    pipeline_steps = [
        ('TRAINING MODELS', 'src/train.py'),
        ('GENERATING SYNTHETIC DATA', 'src/generator.py'),
        ('EVALUATING MODELS', 'src/evaluation.py'),
        ('PRIVACY EVALUATION', 'src/privacy.py')
    ]

    for step_name, script_path in pipeline_steps:
        run_step(step_name, script_path)

    total_execution_time = time.perf_counter() - pipeline_start_time

    print(f'\n{"=" * 60}')
    print('All pipeline stages completed successfully.')
    print(f'Total Execution Time: {total_execution_time:.2f} seconds')
    print(f'{"=" * 60}\n')


if __name__ == '__main__':
    main()