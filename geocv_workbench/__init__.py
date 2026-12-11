from qgis.core import QgsApplication

def classFactory(iface):
    from .processing_provider import Provider
    class Plugin:
        def __init__(self):
            self.provider = None
        def initGui(self):
            self.provider = Provider()
            QgsApplication.processingRegistry().addProvider(self.provider)
        def unload(self):
            if self.provider is not None:
                QgsApplication.processingRegistry().removeProvider(self.provider)
                self.provider = None
    return Plugin()
