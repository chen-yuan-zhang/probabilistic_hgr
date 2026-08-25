//
// CLI entry point for the ground prefix encoder (pandaPIpgrRepairVerify).
// The original binary shipped with this repo was built for macOS/arm64; this
// main reconstructs the command-line interface used by the scripts:
//
//   pandaPIpgrRepairVerify <mode> <model.psas> <plan/observation file> [stopAfter]
//
// with <mode> one of: verify | pgrfo | pgrpo | repair
// stopAfter limits the number of observation actions read (default: all).
//
#include <iostream>
#include <cstdlib>
#include "../htnModel/Model.h"
#include "GroundPrefixEncoding.h"

using namespace std;
using namespace progression;

int main(int argc, char** argv) {
    if (argc < 4) {
        cout << "usage: " << argv[0] << " <verify|pgrfo|pgrpo|repair> <model.psas> <planfile> [stopAfter]" << endl;
        return 1;
    }

    string mode = argv[1];
    encodingType enc;
    if (mode == "verify") {
        enc = Verification;
    } else if (mode == "pgrfo") {
        enc = PGRfo;
    } else if (mode == "pgrpo") {
        enc = PGRpo;
    } else if (mode == "repair") {
        enc = Repair;
    } else {
        cout << "ERROR: unknown mode \"" << mode << "\" (expected verify|pgrfo|pgrpo|repair)" << endl;
        return 1;
    }

    string modelFile = argv[2];
    string planFile = argv[3];
    int stopAfter = (argc > 4) ? atoi(argv[4]) : -1;

    Model* htn = new Model();
    htn->read(modelFile);

    GroundPrefixEncoding gpe;
    gpe.prefixEncoding(htn, planFile, enc, false, stopAfter);

    return 0;
}
