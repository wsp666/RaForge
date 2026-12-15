"""Compatibility of the published Python import paths."""


def test_pipeline_import_paths():
    from raforge import RaForgePipeline
    from raforge.inference import RaForgePipeline as InferencePipeline
    from raforge.pipeline import RaForgePipeline as LegacyPipeline

    assert RaForgePipeline is LegacyPipeline is InferencePipeline
