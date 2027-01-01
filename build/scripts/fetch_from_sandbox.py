from __future__ import print_function
import argparse
import json
import logging
import os
import sys

# Explicitly enable local imports
# Don't forget to add imported scripts to inputs of the calling command!
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import process_command_files as pcf
import fetch_from


def parse_args():
    parser = argparse.ArgumentParser()
    fetch_from.add_common_arguments(parser)
    parser.add_argument('--resource-id', type=int, required=True)
    parser.add_argument('--resource-file', required=True)
    return parser.parse_args(pcf.get_args(sys.argv[1:]))


class ResourceNotPreparedError(Exception):
    # Not the user's fault: the build reports it as an infrastructure error.
    temporary = True


def get_file_name(resource_id, resource_file):
    # The build runner (ya, Larry or a DistBuild worker) downloads the node's resource before the node starts:
    # <dir>/resource is the original file and <dir>/resource_info.json is its Sandbox metadata.
    resource_json = os.path.join(os.path.dirname(resource_file), 'resource_info.json')
    for path in (resource_file, resource_json):
        if not os.path.exists(path):
            raise ResourceNotPreparedError(
                'Resource sbr:{} is not prepared: {} does not exist. '
                'The build runner must download the resource before the node starts.'.format(resource_id, path)
            )
    try:
        with open(resource_json) as f:
            file_name = json.load(f)['file_name']
        if not isinstance(file_name, (str, type(u''))) or not file_name:
            raise ValueError('file_name must be a non-empty string')
    except (IOError, OSError, ValueError, KeyError, TypeError) as e:
        raise ResourceNotPreparedError(
            'Resource sbr:{} is not prepared: invalid metadata in {}: {}'.format(resource_id, resource_json, e)
        )
    return file_name


def main(args):
    file_name = get_file_name(args.resource_id, args.resource_file)
    fetch_from.process(args.resource_file, file_name, args, remove=False)


if __name__ == '__main__':
    args = parse_args()
    fetch_from.setup_logging(args, os.path.basename(__file__))

    try:
        main(args)
    except Exception as e:
        logging.exception(e)
        print(open(args.abs_log_path).read(), file=sys.stderr)
        sys.stderr.flush()

        import error

        sys.exit(error.ExitCodes.INFRASTRUCTURE_ERROR if fetch_from.is_temporary(e) else 1)
