"""Validate the binding before importing a workload."""
import argparse
import runpy
import sys
from .gpu_binding import validate_worker_environment,verify_cuda_identity


def main():
    p=argparse.ArgumentParser();p.add_argument('--expected-gpu-uuid',required=True)
    p.add_argument('--module',required=True);p.add_argument('--verify-cuda',action='store_true')
    p.add_argument('args',nargs=argparse.REMAINDER)
    a=p.parse_args();validate_worker_environment(a.expected_gpu_uuid)
    if a.verify_cuda:verify_cuda_identity(a.expected_gpu_uuid)
    rest=a.args[1:] if a.args[:1]==['--'] else a.args
    sys.argv=[a.module,*rest];runpy.run_module(a.module,run_name='__main__')


if __name__=='__main__':main()
