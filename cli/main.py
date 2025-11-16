#!/usr/bin/env python3
"""AI Scientist - Unified CLI.

This CLI provides access to all components of the AI Scientist platform:
- Clinical trial classification
- Data collection pipeline
- Analytics and visualization
"""

import click

@click.group()
@click.version_option(version="2.0.0")
def cli():
    """AI Scientist - Research Intelligence Platform

    Unified CLI for:
    - Clinical trial classification
    - Data collection pipeline
    - Analytics and visualization dashboard

    Use --help with any command to see detailed usage information.
    """
    pass


# Placeholder for future subcommands
# These would be imported from classifier_cli.py, pipeline_cli.py, etc.


if __name__ == '__main__':
    cli()
