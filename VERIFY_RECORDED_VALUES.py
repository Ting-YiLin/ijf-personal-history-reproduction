"""Compare recorded aggregate values at printed precision; not a raw-data rebuild."""
import csv,json,sys,re
from pathlib import Path
from decimal import Decimal, InvalidOperation
P=Path(__file__).resolve().parent/'verification'/'RECORDED_CELL_VALUES.csv'
pattern=re.compile(r"[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:[eE][+-]?\d+)?")
rows=list(csv.DictReader(P.open(encoding='utf-8'))); fail=[]; unparsed=[]
for i,r in enumerate(rows,2):
 try:
  raw=r['fresh_value']; x=json.loads(raw,parse_float=Decimal,parse_int=Decimal); x=x if isinstance(x,list) else [x]
  s=r['display'].replace('−','-').replace('–','-'); s=re.sub(r'H&M|X5|REES46|B1','',s)
  d=[Decimal(z.replace(',','')) for z in pattern.findall(s)]
  if len(d)!=len(x) or not all(v.is_finite() for v in d+x):raise ValueError
 except (ValueError,InvalidOperation,AttributeError,TypeError):
  unparsed.append(i);continue
 if any(abs(a-b)>Decimal('0.5')*Decimal(10)**a.as_tuple().exponent for a,b in zip(d,x)):fail.append(i)
print(json.dumps({'scope':'recorded aggregate snapshot only','records':len(rows),'numeric_pass':len(rows)-len(fail)-len(unparsed),'unparsed_rows':unparsed,'mismatch_rows':fail}));sys.exit(1 if fail or unparsed else 0)
