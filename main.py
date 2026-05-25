import os
import time

def run_step(step_name,command):

    print(f'\n{step_name}\n')

    start_time = time.time()

    exit_code = os.system(command)

    end_time = time.time()

    execution_time = end_time - start_time

    if exit_code != 0:
        raise RuntimeError(
            f'{step_name} failed with exit code {exit_code}'
        )

    print(f'\n{step_name} completed successfully')

    print(f'Execution Time: {execution_time:.2f} seconds\n')

def main():

    run_step(
        'TRAINING MODELS',
        'python src/train.py'
    )

    run_step(
        'GENERATING SYNTHETIC DATA',
        'python src/generator.py'
    )

    run_step(
        'EVALUATING MODELS',
        'python src/evaluation.py'
    )

    run_step(
        'PRIVACY EVALUATION',
        'python src/privacy.py'
    )

    print('\nAll pipeline stages completed successfully.\n')

if __name__ == '__main__':

    main()