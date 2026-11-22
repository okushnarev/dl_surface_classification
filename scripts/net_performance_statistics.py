import itertools
from argparse import ArgumentParser
import sys
from collections import defaultdict
from dataclasses import replace
from pathlib import Path
from typing import Any

import pandas as pd
from joblib import Memory

# Add project root to PATH
project_root = Path(__file__).resolve().parent.parent
sys.path.append(str(project_root))

from src.utils.paths import ProjectPaths
from src.data.manipulation import get_results
from src.utils.excel import SheetStyles, Style, convert_to_wide_format, extract_stats_from_results, find_better_values, \
    parse_baseline, prepare_paths, write_df_with_style

memory = Memory(project_root / '.math_cache', verbose=0)


def parse_args():
    parser = ArgumentParser('Script for statistical evaluation of neural network')
    parser.add_argument('--nets', nargs='+', default=['rnn'], help='Networks to include in report')
    parser.add_argument('--configs', nargs='+', default=['belyaev_kushnarev'], help='Experiment YAML filename')
    parser.add_argument('--subset', type=str, default='test', metavar='{test, train, full, ...}',
                        help='Data subset to evaluate on')
    parser.add_argument('--baseline_df', type=str, default=None, help='Name of classification report df')
    parser.add_argument('--output_name', type=str, default=None, help='Name of output file to overwrite default')
    parser.add_argument('--column-format', type=str, choices=['separate', 'combined'], default='separate',
                        help='Whether to store mean and std data in separate columns or combined with ±. '
                             'Converted to string. Number of decimals is set with `--decimals`')
    parser.add_argument('--decimals', type=int, default=2,
                        help='Number of decimals to show in ± annotation. Works when `--column-format` is set to `combined`')
    return parser.parse_args()


def main():
    args = parse_args()
    args.ckpt_type = 'stats'
    nets = sorted(args.nets, key=len, reverse=True)

    baseline_path, output_path = prepare_paths(args)
    if args.column_format != 'separate':
        new_out_dir = output_path.parent / args.column_format
        new_out_dir.mkdir(exist_ok=True, parents=True)
        output_path = new_out_dir / output_path.name

    # Process data
    long_sheet_name = 'Main'
    wide_sheet_name = 'Main_Wide'
    print('Loading results')
    main_df_rows, metrics_dfs = extract_multi_seed_stats(
        nets,
        args.configs,
        args.subset,
        long_sheet_name,
        wide_sheet_name,
    )

    # Prep main df
    main_df = pd.DataFrame(list(itertools.chain(*main_df_rows)))
    main_df_unique_cols = main_df[['Net', 'Feature set', 'Stats']].drop_duplicates()
    main_df_stats = (
        main_df
        .groupby(['Net', 'Feature set'])
        .agg(
            Accuracy=('Accuracy', 'mean'),
            Accuracy_std=('Accuracy', 'std'),
        )
        .reset_index()
    )
    main_df_stats = main_df_stats.merge(main_df_unique_cols, on=['Net', 'Feature set'], how='left')
    wide_main_df_stats = convert_to_wide_format(main_df_stats)

    # Prep metrics
    metric_cols = ['Precision', 'Recall', 'F1-score']
    metrics_df_stats = {}
    for key in metrics_dfs[0].keys():
        df = pd.concat([d[key] for d in metrics_dfs], ignore_index=True)
        df = df.groupby('Surface')[metric_cols].agg(
            **{
                k: v
                for col in metric_cols
                for k, v in {col: (col, 'mean'), f'{col}_std': (col, 'std')}.items()
            }
        ).reset_index()
        df = df.merge(metrics_dfs[0][key][['Surface', 'Back to main']], on='Surface', how='left')
        surf_idx = [idx for idx, x in enumerate(df['Surface'].tolist()) if not ' avg' in x]
        stats_idx = [idx for idx, x in enumerate(df['Surface'].tolist()) if ' avg' in x]
        new_idx = surf_idx + stats_idx
        df = df.reindex(new_idx)
        metrics_df_stats[key] = df

    baseline_accuracy_value, baseline_stats_df = parse_baseline(baseline_path)
    # Prep baseline accuracy dfs
    base_acc_long = None
    base_acc_wide = None
    if baseline_accuracy_value:
        base_acc_long = main_df_stats[['Stats', 'Accuracy']].copy()
        base_acc_long['Accuracy'] = baseline_accuracy_value

        base_acc_wide = wide_main_df_stats.copy()
        base_acc_wide.iloc[0:, 1:] = baseline_accuracy_value

    with pd.ExcelWriter(output_path, engine='xlsxwriter') as writer:
        # Base style
        base_style = Style()

        # Set font params to entire workbook for proper auto-width computation
        workbook = writer.book
        workbook.formats[0].set_font_name(base_style['font_name'])
        workbook.formats[0].set_font_size(base_style['font_size'])

        # Other styles
        header_style = base_style.copy()
        header_style.set(bottom=1, bold=1)

        better_stats_style = base_style.copy()
        better_stats_style.set(bold=1)

        link_style = base_style.copy()
        link_style.set(font_color='blue', underline=1)

        separator_style = base_style.copy()
        separator_style.set(top=1)

        sheet_style = SheetStyles(
            base=base_style,
            header=header_style,
            link=link_style,
            better_stats=better_stats_style,
            separator=separator_style,
        )

        # Write long Main df
        better_stats_idx = find_better_values(main_df_stats, base_acc_long, 'Stats')
        mdf_long_export = main_df_stats
        if args.column_format == 'combined':
            mdf_long_export = combine_columns(mdf_long_export, 'Accuracy', 'Accuracy_std', args.decimals)

        write_df_with_style(
            writer=writer,
            sheet_name=long_sheet_name,
            df=mdf_long_export,
            sheet_style=sheet_style,
            link_cols='Stats',
            better_stats_idx=better_stats_idx,
            index_col='Stats',
        )

        # Find better_stats_idx for wide format
        numeric_df_wide = convert_to_wide_format(main_df_stats, 'Accuracy')
        better_stats_idx = find_better_values(numeric_df_wide, base_acc_wide, 'Net')
        better_stats_style_wide = better_stats_style + link_style
        wide_sheet_style = replace(sheet_style, better_stats=better_stats_style_wide)

        # Write wide Main df
        mdf_wide_export = wide_main_df_stats
        if args.column_format == 'combined':
            mdf_wide_export = convert_to_wide_format(mdf_long_export)

        write_df_with_style(
            writer=writer,
            sheet_name=wide_sheet_name,
            df=mdf_wide_export,
            sheet_style=wide_sheet_style,
            link_cols=wide_main_df_stats.columns.tolist()[1:],  # Ignoring 'Net' column (non-numeric)
            better_stats_idx=better_stats_idx,
        )

        # Write numeric wide main df
        if args.column_format == 'combined':
            numeric_df_wide = convert_to_wide_format(mdf_long_export, 'Accuracy')

        write_df_with_style(
            writer=writer,
            sheet_name=f'{wide_sheet_name}_raw',
            df=numeric_df_wide,
            sheet_style=sheet_style,
            better_stats_idx=better_stats_idx,
        )

        for sheet_name, _df in metrics_df_stats.items():
            better_stats_idx = find_better_values(_df, baseline_stats_df, 'Surface')
            if args.column_format == 'combined':
                better_stats_idx = find_better_values(
                    _df.drop([f'{c}_std' for c in metric_cols], axis=1),
                    baseline_stats_df,
                    'Surface'
                )
                for col in metric_cols:
                    _df = combine_columns(_df, col, f'{col}_std', args.decimals)

            write_df_with_style(
                writer=writer,
                sheet_name=sheet_name,
                df=_df,
                sheet_style=sheet_style,
                link_cols='Back to main',
                better_stats_idx=better_stats_idx,
                index_col='Surface',
            )
    print(f'Saving results to: {output_path}')


def combine_columns(
        df: pd.DataFrame,
        col_mean: str,
        col_std: str,
        decimals: int
) -> pd.DataFrame:
    df = df.copy()
    df[col_mean] = (
            df[col_mean].map(f'{{:.{decimals}f}}'.format)
            + ' ± '
            + df[col_std].map(f'{{:.{decimals}f}}'.format)
    )
    df = df.drop(col_std, axis=1)
    return df


@memory.cache
def extract_multi_seed_stats(
        nets: list[str],
        configs: list[str],
        subset: str,
        long_sheet_name: str = 'Main',
        wide_sheet_name: str = 'Main_Wide'
) -> tuple[list[dict[str, Any]], list[dict[str, pd.DataFrame]]]:
    first_raw_results = get_results(nets, configs, 'last', subset)
    # Seeded results
    seeded_configs = {cfg: defaultdict(list) for cfg in configs}
    for cfg in configs:
        for net in nets:
            cfg_paths = list(ProjectPaths.get_experiment_config_path(net, cfg).parent.glob(f'{cfg}_s*'))
            cfg_names = [p.stem for p in cfg_paths]
            seeded_configs[cfg][net].extend(cfg_names)
    seeded_configs = {cfg: list(zip(*l.values())) for cfg, l in seeded_configs.items()}
    seeded_configs = [list(itertools.chain(*item)) for item in zip(*seeded_configs.values())]
    seeded_raw_results = [get_results(nets, cfg, 'best', subset) for cfg in seeded_configs]
    print()
    # Stats
    main_df_rows, metrics_dfs = zip(*(
        extract_stats_from_results(_r, [long_sheet_name, wide_sheet_name])
        for _r in [first_raw_results] + seeded_raw_results
    ))
    return main_df_rows, metrics_dfs


if __name__ == '__main__':
    main()
