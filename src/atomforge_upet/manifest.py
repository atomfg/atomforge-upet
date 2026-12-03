from atomforge_core.registry.model_manifest import ModelManifest

upet_manifest = ModelManifest(
    kind="upet",
    model_spec="atomforge_upet.spec:UPET",
    executor_cls="atomforge_upet.executor:UPETExecutor",
    supported_properties="atomforge_upet.definitions:UPETSupportedProperties",
    environment_factory_cls="atomforge_upet.environment:UPETEnvironmentFactory",
    metadata="atomforge_upet.definitions:UPETMetadata",
    resource_capabilities="atomforge_upet.definitions:UPETResourceCapabilities",
    distribution=["atomforge_upet"],
    probe="atomforge_runtime.probes.torch_probe:torch_probe",
    variant_info="atomforge_upet.definitions:upet_variant_info",
)
