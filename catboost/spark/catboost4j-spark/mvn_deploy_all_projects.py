#!/usr/bin/env python
#
# All additional arguments passed to this script are forwarded to the `mvn deploy` commands for each project
#

import os
import subprocess
import sys


current_dir = os.path.dirname(os.path.realpath(__file__))
mvn_deploy_args = ' '.join(sys.argv[1:])

projects_dir = os.path.join(current_dir, 'projects')

commands = [
    'cd ' + current_dir + ' && ./generate_projects/generate.py'
]
commands += [
    'cd ' + os.path.join(projects_dir, mvn_project_subdir) + f' && export JAVA_HOME=$JAVA_HOME_{java_version}_X64 && mvn deploy ' + mvn_deploy_args
    for java_version, mvn_project_subdir in [
        (8, 'spark_3.5_2.12'),
        (8, 'spark_3.5_2.13'),
        (17, os.path.join('spark_4.0_2.13', 'core')),
        (17, os.path.join('spark_4.1_2.13', 'core')),
        (17, os.path.join('spark_4.2_2.13', 'core')),
    ]
]


for command in commands:
    print ('Executing ', command)
    subprocess.check_call(command, shell=True)
