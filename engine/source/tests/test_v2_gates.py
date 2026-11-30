import csv,json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import run_reproduce as reproduce
from receipt_binding import make_fresh_receipt,validate_fresh_receipt

TEST_TEMP_ROOT=Path(__file__).resolve().parents[1]/'.gate_test_tmp'
def temporary_directory():
    TEST_TEMP_ROOT.mkdir(parents=True,exist_ok=True)
    return tempfile.TemporaryDirectory(dir=TEST_TEMP_ROOT)

class GateRegression(unittest.TestCase):
    def test_provider_role_roster(self):
        # Exercise the current four-market preflight rather than removed V2 API.
        with temporary_directory() as td:
            p=Path(td); cfg=json.loads((reproduce.ROOT/'LOCAL_REPRO_BINDINGS.example.json').read_text()); reg={}
            for market,entries in cfg['markets'].items():
                for row in entries:
                    role=row['role']; f=p/(market+'_'+role); f.write_text(market+role)
                    row.update(path=str(f),sha256=reproduce.sha(f))
                    reg[(market,{'transactions_provider_raw':'transactions_zip','articles_provider_raw':'articles_csv'}.get(role,role) if market=='HM' else role)]=row['sha256']
            f=p/'design.json'; f.write_text('{}'); h=reproduce.sha(f); cfg['designs']['rees_frozen_config']={'path':str(f),'sha256':h}
            original=cfg['markets']['GROCERY']; c=p/'cfg.json'
            with patch.object(reproduce,'role_register',return_value=reg),patch.object(reproduce,'EXPECTED_DESIGN_SHA',{'rees_frozen_config':h}):
                for items,good in [([],False),(original[:-1],False),(original+[original[0]],False),(original+[dict(role='fake',path='',sha256=None)],False),(original,True)]:
                    cfg['markets']['GROCERY']=items;c.write_text(json.dumps(cfg))
                    if good:self.assertEqual(reproduce.validate_bindings(c)[1]['status'],'PASS')
                    else:
                        with self.assertRaises(ValueError):reproduce.validate_bindings(c)
                cfg['markets']['GROCERY']=original;c.write_text(json.dumps(cfg));f.write_text('{"tampered":true}')
                with self.assertRaises(ValueError):reproduce.validate_bindings(c)
    def test_nll_invalid_and_missing(self):
        with temporary_directory() as td:
            p=Path(td)/'out';p.write_bytes(b'synthetic')
            r=make_fresh_receipt(run_id='test',stage='s',market='HM',arm='a',input_hashes={},code_hashes={},science_lock_sha256='a',environment_sha256='b',outputs={'out':p},nll=1.,anchor_nll=1.)
            expected=dict(expected_run_id='test',expected_stage='s',expected_market='HM',expected_arm='a',
                          expected_inputs={},expected_code_hashes={},expected_science_lock_sha256='a',
                          expected_environment_sha256='b',expected_outputs={'out':p})
            for v in (float('nan'),float('inf'),float('-inf'),-1.,True,'1',None):
                with self.subTest(v=v):
                    with self.assertRaises(ValueError):validate_fresh_receipt(dict(r,nll=v),**expected)
            with self.assertRaises(ValueError):validate_fresh_receipt(dict(r,status='FAILED'),**expected)
            with self.assertRaises(ValueError):validate_fresh_receipt(r,**expected,nll_tolerance=float('nan'))
            validate_fresh_receipt(r,**expected)
            for key,value in [('run_id','other'),('stage','other'),('market','X5'),('arm','B1'),('exit_code',1)]:
                with self.subTest(identity=key):
                    with self.assertRaises(ValueError):validate_fresh_receipt(dict(r,**{key:value}),**expected)
    def test_hydrated_r15_import_and_manifest(self):
        import subprocess,sys
        r=Path(__file__).resolve().parents[1]/'r15_engine'
        subprocess.run([sys.executable,'-B','-c','import infra; assert len(infra.EXPECTED)==4; infra.verify_package()'],cwd=r,check=True)
if __name__=='__main__':unittest.main()
