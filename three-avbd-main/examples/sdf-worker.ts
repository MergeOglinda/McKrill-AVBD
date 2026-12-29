import { installSdfWorker, type SdfWorkerScope } from '../src/lib/sdf.ts';
installSdfWorker(self as unknown as SdfWorkerScope);
