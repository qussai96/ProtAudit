import json
from pathlib import Path
import unittest

import torch
import score

ROOT=Path(__file__).resolve().parents[1]


class ClassifierTests(unittest.TestCase):
    def test_all_shipped_checkpoint_hashes_metadata_and_strict_loading(self):
        manifest=json.loads((ROOT/'models/manifest.json').read_text())
        entries=[(info,['negative','positive']) for info in manifest['models'].values()]
        info=manifest['diagnostic_model'];entries.append((info,info['classes']))
        for info,classes in entries:
            path=ROOT/info['checkpoint']
            self.assertEqual(score.sha256(path),info['sha256'])
            checkpoint=torch.load(path,map_location='cpu',weights_only=False)
            score.validate_classifier_metadata(checkpoint,info,classes)
            binary=classes==['negative','positive']
            model=(score.mlp_class(torch,info['dimension'])() if binary else
                   score.diagnostic_mlp_class(torch,info['dimension'],len(classes))()).eval()
            model.load_state_dict(checkpoint['model_state_dict'],strict=True)
            with torch.no_grad():output=model(torch.zeros(3,info['dimension']))
            self.assertTrue(torch.isfinite(output).all())

    def test_bad_metadata_rejected(self):
        base=dict(dimension=1024,outputs=1,classes=['negative','positive'])
        info=dict(dimension=1024)
        for change in (dict(dimension=320),dict(layers=2),dict(outputs=4),
                       dict(classes=['positive','negative']),dict(hidden=[512,256,171])):
            with self.subTest(change=change),self.assertRaises(ValueError):
                score.validate_classifier_metadata(dict(base,**change),info,['negative','positive'])

    def test_legacy_metadata_supported(self):
        score.validate_classifier_metadata(dict(dimension=1024,layers=3),dict(dimension=1024),['negative','positive'])
        score.validate_classifier_metadata(dict(dimension=1024,hidden=[512,256,170],classes=['chimeric']),
                                           dict(dimension=1024),['chimeric'])

    def test_release_thresholds_and_class_order(self):
        manifest=json.loads((ROOT/'models/manifest.json').read_text())
        release=json.loads((ROOT/'models/classifier_release.json').read_text())
        for encoder,info in manifest['models'].items():
            self.assertEqual(info['validation_threshold'],release['sources'][encoder]['validation_threshold'])
        self.assertEqual(manifest['diagnostic_model']['classes'],
                         ['chimeric','splice_artifact','terminal_abnormal','spurious_orfs'])

if __name__=='__main__':unittest.main()
