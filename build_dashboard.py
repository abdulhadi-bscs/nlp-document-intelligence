from pathlib import Path
p=Path(__file__).resolve().parent
raw=(p/'results/dashboard_data.json').read_text().replace('<','\\u003c')
(p/'index.html').write_text((p/'docs/template.html').read_text().replace('__DASHBOARD_DATA__',raw))
