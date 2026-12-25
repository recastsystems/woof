// exp, log, pow (binary64) and expf, logf, powf (binary32) as glibc computes them on x86-64 with FMA,
// bit for bit: Arm optimized-routines v24.01 (exp.c, log.c, pow.c, expf.c, logf.c, powf.c and their data),
// the source glibc 2.28 and later carries, with each product-sum fused where the compiler fuses it there.
// Copyright (c) 2017-2023, Arm Limited. SPDX-License-Identifier: MIT
// Full text: licenses/LICENSE-Arm-optimized-routines-MIT.txt.
// Finite arguments whose results are finite and normal only: that is what the lookup tables ask for.
#ifndef GPUWM_GLIBC_LIBM64_CUH
#define GPUWM_GLIBC_LIBM64_CUH
GL_TABLE unsigned long long gl_exp_tab[256] = {
    0x0ULL, 0x3ff0000000000000ULL, 0x3c9b3b4f1a88bf6eULL, 0x3feff63da9fb3335ULL,
    0xbc7160139cd8dc5dULL, 0x3fefec9a3e778061ULL, 0xbc905e7a108766d1ULL, 0x3fefe315e86e7f85ULL,
    0x3c8cd2523567f613ULL, 0x3fefd9b0d3158574ULL, 0xbc8bce8023f98efaULL, 0x3fefd06b29ddf6deULL,
    0x3c60f74e61e6c861ULL, 0x3fefc74518759bc8ULL, 0x3c90a3e45b33d399ULL, 0x3fefbe3ecac6f383ULL,
    0x3c979aa65d837b6dULL, 0x3fefb5586cf9890fULL, 0x3c8eb51a92fdeffcULL, 0x3fefac922b7247f7ULL,
    0x3c3ebe3d702f9cd1ULL, 0x3fefa3ec32d3d1a2ULL, 0xbc6a033489906e0bULL, 0x3fef9b66affed31bULL,
    0xbc9556522a2fbd0eULL, 0x3fef9301d0125b51ULL, 0xbc5080ef8c4eea55ULL, 0x3fef8abdc06c31ccULL,
    0xbc91c923b9d5f416ULL, 0x3fef829aaea92de0ULL, 0x3c80d3e3e95c55afULL, 0x3fef7a98c8a58e51ULL,
    0xbc801b15eaa59348ULL, 0x3fef72b83c7d517bULL, 0xbc8f1ff055de323dULL, 0x3fef6af9388c8deaULL,
    0x3c8b898c3f1353bfULL, 0x3fef635beb6fcb75ULL, 0xbc96d99c7611eb26ULL, 0x3fef5be084045cd4ULL,
    0x3c9aecf73e3a2f60ULL, 0x3fef54873168b9aaULL, 0xbc8fe782cb86389dULL, 0x3fef4d5022fcd91dULL,
    0x3c8a6f4144a6c38dULL, 0x3fef463b88628cd6ULL, 0x3c807a05b0e4047dULL, 0x3fef3f49917ddc96ULL,
    0x3c968efde3a8a894ULL, 0x3fef387a6e756238ULL, 0x3c875e18f274487dULL, 0x3fef31ce4fb2a63fULL,
    0x3c80472b981fe7f2ULL, 0x3fef2b4565e27cddULL, 0xbc96b87b3f71085eULL, 0x3fef24dfe1f56381ULL,
    0x3c82f7e16d09ab31ULL, 0x3fef1e9df51fdee1ULL, 0xbc3d219b1a6fbffaULL, 0x3fef187fd0dad990ULL,
    0x3c8b3782720c0ab4ULL, 0x3fef1285a6e4030bULL, 0x3c6e149289cecb8fULL, 0x3fef0cafa93e2f56ULL,
    0x3c834d754db0abb6ULL, 0x3fef06fe0a31b715ULL, 0x3c864201e2ac744cULL, 0x3fef0170fc4cd831ULL,
    0x3c8fdd395dd3f84aULL, 0x3feefc08b26416ffULL, 0xbc86a3803b8e5b04ULL, 0x3feef6c55f929ff1ULL,
    0xbc924aedcc4b5068ULL, 0x3feef1a7373aa9cbULL, 0xbc9907f81b512d8eULL, 0x3feeecae6d05d866ULL,
    0xbc71d1e83e9436d2ULL, 0x3feee7db34e59ff7ULL, 0xbc991919b3ce1b15ULL, 0x3feee32dc313a8e5ULL,
    0x3c859f48a72a4c6dULL, 0x3feedea64c123422ULL, 0xbc9312607a28698aULL, 0x3feeda4504ac801cULL,
    0xbc58a78f4817895bULL, 0x3feed60a21f72e2aULL, 0xbc7c2c9b67499a1bULL, 0x3feed1f5d950a897ULL,
    0x3c4363ed60c2ac11ULL, 0x3feece086061892dULL, 0x3c9666093b0664efULL, 0x3feeca41ed1d0057ULL,
    0x3c6ecce1daa10379ULL, 0x3feec6a2b5c13cd0ULL, 0x3c93ff8e3f0f1230ULL, 0x3feec32af0d7d3deULL,
    0x3c7690cebb7aafb0ULL, 0x3feebfdad5362a27ULL, 0x3c931dbdeb54e077ULL, 0x3feebcb299fddd0dULL,
    0xbc8f94340071a38eULL, 0x3feeb9b2769d2ca7ULL, 0xbc87deccdc93a349ULL, 0x3feeb6daa2cf6642ULL,
    0xbc78dec6bd0f385fULL, 0x3feeb42b569d4f82ULL, 0xbc861246ec7b5cf6ULL, 0x3feeb1a4ca5d920fULL,
    0x3c93350518fdd78eULL, 0x3feeaf4736b527daULL, 0x3c7b98b72f8a9b05ULL, 0x3feead12d497c7fdULL,
    0x3c9063e1e21c5409ULL, 0x3feeab07dd485429ULL, 0x3c34c7855019c6eaULL, 0x3feea9268a5946b7ULL,
    0x3c9432e62b64c035ULL, 0x3feea76f15ad2148ULL, 0xbc8ce44a6199769fULL, 0x3feea5e1b976dc09ULL,
    0xbc8c33c53bef4da8ULL, 0x3feea47eb03a5585ULL, 0xbc845378892be9aeULL, 0x3feea34634ccc320ULL,
    0xbc93cedd78565858ULL, 0x3feea23882552225ULL, 0x3c5710aa807e1964ULL, 0x3feea155d44ca973ULL,
    0xbc93b3efbf5e2228ULL, 0x3feea09e667f3bcdULL, 0xbc6a12ad8734b982ULL, 0x3feea012750bdabfULL,
    0xbc6367efb86da9eeULL, 0x3fee9fb23c651a2fULL, 0xbc80dc3d54e08851ULL, 0x3fee9f7df9519484ULL,
    0xbc781f647e5a3ecfULL, 0x3fee9f75e8ec5f74ULL, 0xbc86ee4ac08b7db0ULL, 0x3fee9f9a48a58174ULL,
    0xbc8619321e55e68aULL, 0x3fee9feb564267c9ULL, 0x3c909ccb5e09d4d3ULL, 0x3feea0694fde5d3fULL,
    0xbc7b32dcb94da51dULL, 0x3feea11473eb0187ULL, 0x3c94ecfd5467c06bULL, 0x3feea1ed0130c132ULL,
    0x3c65ebe1abd66c55ULL, 0x3feea2f336cf4e62ULL, 0xbc88a1c52fb3cf42ULL, 0x3feea427543e1a12ULL,
    0xbc9369b6f13b3734ULL, 0x3feea589994cce13ULL, 0xbc805e843a19ff1eULL, 0x3feea71a4623c7adULL,
    0xbc94d450d872576eULL, 0x3feea8d99b4492edULL, 0x3c90ad675b0e8a00ULL, 0x3feeaac7d98a6699ULL,
    0x3c8db72fc1f0eab4ULL, 0x3feeace5422aa0dbULL, 0xbc65b6609cc5e7ffULL, 0x3feeaf3216b5448cULL,
    0x3c7bf68359f35f44ULL, 0x3feeb1ae99157736ULL, 0xbc93091fa71e3d83ULL, 0x3feeb45b0b91ffc6ULL,
    0xbc5da9b88b6c1e29ULL, 0x3feeb737b0cdc5e5ULL, 0xbc6c23f97c90b959ULL, 0x3feeba44cbc8520fULL,
    0xbc92434322f4f9aaULL, 0x3feebd829fde4e50ULL, 0xbc85ca6cd7668e4bULL, 0x3feec0f170ca07baULL,
    0x3c71affc2b91ce27ULL, 0x3feec49182a3f090ULL, 0x3c6dd235e10a73bbULL, 0x3feec86319e32323ULL,
    0xbc87c50422622263ULL, 0x3feecc667b5de565ULL, 0x3c8b1c86e3e231d5ULL, 0x3feed09bec4a2d33ULL,
    0xbc91bbd1d3bcbb15ULL, 0x3feed503b23e255dULL, 0x3c90cc319cee31d2ULL, 0x3feed99e1330b358ULL,
    0x3c8469846e735ab3ULL, 0x3feede6b5579fdbfULL, 0xbc82dfcd978e9db4ULL, 0x3feee36bbfd3f37aULL,
    0x3c8c1a7792cb3387ULL, 0x3feee89f995ad3adULL, 0xbc907b8f4ad1d9faULL, 0x3feeee07298db666ULL,
    0xbc55c3d956dcaebaULL, 0x3feef3a2b84f15fbULL, 0xbc90a40e3da6f640ULL, 0x3feef9728de5593aULL,
    0xbc68d6f438ad9334ULL, 0x3feeff76f2fb5e47ULL, 0xbc91eee26b588a35ULL, 0x3fef05b030a1064aULL,
    0x3c74ffd70a5fddcdULL, 0x3fef0c1e904bc1d2ULL, 0xbc91bdfbfa9298acULL, 0x3fef12c25bd71e09ULL,
    0x3c736eae30af0cb3ULL, 0x3fef199bdd85529cULL, 0x3c8ee3325c9ffd94ULL, 0x3fef20ab5fffd07aULL,
    0x3c84e08fd10959acULL, 0x3fef27f12e57d14bULL, 0x3c63cdaf384e1a67ULL, 0x3fef2f6d9406e7b5ULL,
    0x3c676b2c6c921968ULL, 0x3fef3720dcef9069ULL, 0xbc808a1883ccb5d2ULL, 0x3fef3f0b555dc3faULL,
    0xbc8fad5d3ffffa6fULL, 0x3fef472d4a07897cULL, 0xbc900dae3875a949ULL, 0x3fef4f87080d89f2ULL,
    0x3c74a385a63d07a7ULL, 0x3fef5818dcfba487ULL, 0xbc82919e2040220fULL, 0x3fef60e316c98398ULL,
    0x3c8e5a50d5c192acULL, 0x3fef69e603db3285ULL, 0x3c843a59ac016b4bULL, 0x3fef7321f301b460ULL,
    0xbc82d52107b43e1fULL, 0x3fef7c97337b9b5fULL, 0xbc892ab93b470dc9ULL, 0x3fef864614f5a129ULL,
    0x3c74b604603a88d3ULL, 0x3fef902ee78b3ff6ULL, 0x3c83c5ec519d7271ULL, 0x3fef9a51fbc74c83ULL,
    0xbc8ff7128fd391f0ULL, 0x3fefa4afa2a490daULL, 0xbc8dae98e223747dULL, 0x3fefaf482d8e67f1ULL,
    0x3c8ec3bc41aa2008ULL, 0x3fefba1bee615a27ULL, 0x3c842b94c3a9eb32ULL, 0x3fefc52b376bba97ULL,
    0x3c8a64a931d185eeULL, 0x3fefd0765b6e4540ULL, 0xbc8e37bae43be3edULL, 0x3fefdbfdad9cbe14ULL,
    0x3c77893b4d91cd9dULL, 0x3fefe7c1819e90d8ULL, 0x3c5305c14160cc89ULL, 0x3feff3c22b8f71f1ULL,
};
GL_TABLE unsigned long long gl_pow_tab[384] = {
    0x3ff6a00000000000ULL, 0xbfd62c82f2b9c800ULL, 0x3cfab42428375680ULL,
    0x3ff6800000000000ULL, 0xbfd5d1bdbf580800ULL, 0xbd1ca508d8e0f720ULL,
    0x3ff6600000000000ULL, 0xbfd5767717455800ULL, 0xbd2362a4d5b6506dULL,
    0x3ff6400000000000ULL, 0xbfd51aad872df800ULL, 0xbce684e49eb067d5ULL,
    0x3ff6200000000000ULL, 0xbfd4be5f95777800ULL, 0xbd041b6993293ee0ULL,
    0x3ff6000000000000ULL, 0xbfd4618bc21c6000ULL, 0x3d13d82f484c84ccULL,
    0x3ff5e00000000000ULL, 0xbfd404308686a800ULL, 0x3cdc42f3ed820b3aULL,
    0x3ff5c00000000000ULL, 0xbfd3a64c55694800ULL, 0x3d20b1c686519460ULL,
    0x3ff5a00000000000ULL, 0xbfd347dd9a988000ULL, 0x3d25594dd4c58092ULL,
    0x3ff5800000000000ULL, 0xbfd2e8e2bae12000ULL, 0x3d267b1e99b72bd8ULL,
    0x3ff5600000000000ULL, 0xbfd2895a13de8800ULL, 0x3d15ca14b6cfb03fULL,
    0x3ff5600000000000ULL, 0xbfd2895a13de8800ULL, 0x3d15ca14b6cfb03fULL,
    0x3ff5400000000000ULL, 0xbfd22941fbcf7800ULL, 0xbd165a242853da76ULL,
    0x3ff5200000000000ULL, 0xbfd1c898c1699800ULL, 0xbd1fafbc68e75404ULL,
    0x3ff5000000000000ULL, 0xbfd1675cababa800ULL, 0x3d1f1fc63382a8f0ULL,
    0x3ff4e00000000000ULL, 0xbfd1058bf9ae4800ULL, 0xbd26a8c4fd055a66ULL,
    0x3ff4c00000000000ULL, 0xbfd0a324e2739000ULL, 0xbd0c6bee7ef4030eULL,
    0x3ff4a00000000000ULL, 0xbfd0402594b4d000ULL, 0xbcf036b89ef42d7fULL,
    0x3ff4a00000000000ULL, 0xbfd0402594b4d000ULL, 0xbcf036b89ef42d7fULL,
    0x3ff4800000000000ULL, 0xbfcfb9186d5e4000ULL, 0x3d0d572aab993c87ULL,
    0x3ff4600000000000ULL, 0xbfcef0adcbdc6000ULL, 0x3d2b26b79c86af24ULL,
    0x3ff4400000000000ULL, 0xbfce27076e2af000ULL, 0xbd172f4f543fff10ULL,
    0x3ff4200000000000ULL, 0xbfcd5c216b4fc000ULL, 0x3d21ba91bbca681bULL,
    0x3ff4000000000000ULL, 0xbfcc8ff7c79aa000ULL, 0x3d27794f689f8434ULL,
    0x3ff4000000000000ULL, 0xbfcc8ff7c79aa000ULL, 0x3d27794f689f8434ULL,
    0x3ff3e00000000000ULL, 0xbfcbc286742d9000ULL, 0x3d194eb0318bb78fULL,
    0x3ff3c00000000000ULL, 0xbfcaf3c94e80c000ULL, 0x3cba4e633fcd9066ULL,
    0x3ff3a00000000000ULL, 0xbfca23bc1fe2b000ULL, 0xbd258c64dc46c1eaULL,
    0x3ff3a00000000000ULL, 0xbfca23bc1fe2b000ULL, 0xbd258c64dc46c1eaULL,
    0x3ff3800000000000ULL, 0xbfc9525a9cf45000ULL, 0xbd2ad1d904c1d4e3ULL,
    0x3ff3600000000000ULL, 0xbfc87fa06520d000ULL, 0x3d2bbdbf7fdbfa09ULL,
    0x3ff3400000000000ULL, 0xbfc7ab890210e000ULL, 0x3d2bdb9072534a58ULL,
    0x3ff3400000000000ULL, 0xbfc7ab890210e000ULL, 0x3d2bdb9072534a58ULL,
    0x3ff3200000000000ULL, 0xbfc6d60fe719d000ULL, 0xbd10e46aa3b2e266ULL,
    0x3ff3000000000000ULL, 0xbfc5ff3070a79000ULL, 0xbd1e9e439f105039ULL,
    0x3ff3000000000000ULL, 0xbfc5ff3070a79000ULL, 0xbd1e9e439f105039ULL,
    0x3ff2e00000000000ULL, 0xbfc526e5e3a1b000ULL, 0xbd20de8b90075b8fULL,
    0x3ff2c00000000000ULL, 0xbfc44d2b6ccb8000ULL, 0x3d170cc16135783cULL,
    0x3ff2c00000000000ULL, 0xbfc44d2b6ccb8000ULL, 0x3d170cc16135783cULL,
    0x3ff2a00000000000ULL, 0xbfc371fc201e9000ULL, 0x3cf178864d27543aULL,
    0x3ff2800000000000ULL, 0xbfc29552f81ff000ULL, 0xbd248d301771c408ULL,
    0x3ff2600000000000ULL, 0xbfc1b72ad52f6000ULL, 0xbd2e80a41811a396ULL,
    0x3ff2600000000000ULL, 0xbfc1b72ad52f6000ULL, 0xbd2e80a41811a396ULL,
    0x3ff2400000000000ULL, 0xbfc0d77e7cd09000ULL, 0x3d0a699688e85bf4ULL,
    0x3ff2400000000000ULL, 0xbfc0d77e7cd09000ULL, 0x3d0a699688e85bf4ULL,
    0x3ff2200000000000ULL, 0xbfbfec9131dbe000ULL, 0xbd2575545ca333f2ULL,
    0x3ff2000000000000ULL, 0xbfbe27076e2b0000ULL, 0x3d2a342c2af0003cULL,
    0x3ff2000000000000ULL, 0xbfbe27076e2b0000ULL, 0x3d2a342c2af0003cULL,
    0x3ff1e00000000000ULL, 0xbfbc5e548f5bc000ULL, 0xbd1d0c57585fbe06ULL,
    0x3ff1c00000000000ULL, 0xbfba926d3a4ae000ULL, 0x3d253935e85baac8ULL,
    0x3ff1c00000000000ULL, 0xbfba926d3a4ae000ULL, 0x3d253935e85baac8ULL,
    0x3ff1a00000000000ULL, 0xbfb8c345d631a000ULL, 0x3d137c294d2f5668ULL,
    0x3ff1a00000000000ULL, 0xbfb8c345d631a000ULL, 0x3d137c294d2f5668ULL,
    0x3ff1800000000000ULL, 0xbfb6f0d28ae56000ULL, 0xbd269737c93373daULL,
    0x3ff1600000000000ULL, 0xbfb51b073f062000ULL, 0x3d1f025b61c65e57ULL,
    0x3ff1600000000000ULL, 0xbfb51b073f062000ULL, 0x3d1f025b61c65e57ULL,
    0x3ff1400000000000ULL, 0xbfb341d7961be000ULL, 0x3d2c5edaccf913dfULL,
    0x3ff1400000000000ULL, 0xbfb341d7961be000ULL, 0x3d2c5edaccf913dfULL,
    0x3ff1200000000000ULL, 0xbfb16536eea38000ULL, 0x3d147c5e768fa309ULL,
    0x3ff1000000000000ULL, 0xbfaf0a30c0118000ULL, 0x3d2d599e83368e91ULL,
    0x3ff1000000000000ULL, 0xbfaf0a30c0118000ULL, 0x3d2d599e83368e91ULL,
    0x3ff0e00000000000ULL, 0xbfab42dd71198000ULL, 0x3d1c827ae5d6704cULL,
    0x3ff0e00000000000ULL, 0xbfab42dd71198000ULL, 0x3d1c827ae5d6704cULL,
    0x3ff0c00000000000ULL, 0xbfa77458f632c000ULL, 0xbd2cfc4634f2a1eeULL,
    0x3ff0c00000000000ULL, 0xbfa77458f632c000ULL, 0xbd2cfc4634f2a1eeULL,
    0x3ff0a00000000000ULL, 0xbfa39e87b9fec000ULL, 0x3cf502b7f526feaaULL,
    0x3ff0a00000000000ULL, 0xbfa39e87b9fec000ULL, 0x3cf502b7f526feaaULL,
    0x3ff0800000000000ULL, 0xbf9f829b0e780000ULL, 0xbd2980267c7e09e4ULL,
    0x3ff0800000000000ULL, 0xbf9f829b0e780000ULL, 0xbd2980267c7e09e4ULL,
    0x3ff0600000000000ULL, 0xbf97b91b07d58000ULL, 0xbd288d5493faa639ULL,
    0x3ff0400000000000ULL, 0xbf8fc0a8b0fc0000ULL, 0xbcdf1e7cf6d3a69cULL,
    0x3ff0400000000000ULL, 0xbf8fc0a8b0fc0000ULL, 0xbcdf1e7cf6d3a69cULL,
    0x3ff0200000000000ULL, 0xbf7fe02a6b100000ULL, 0xbd19e23f0dda40e4ULL,
    0x3ff0200000000000ULL, 0xbf7fe02a6b100000ULL, 0xbd19e23f0dda40e4ULL,
    0x3ff0000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL,
    0x3ff0000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL,
    0x3fefc00000000000ULL, 0x3f80101575890000ULL, 0xbd10c76b999d2be8ULL,
    0x3fef800000000000ULL, 0x3f90205658938000ULL, 0xbd23dc5b06e2f7d2ULL,
    0x3fef400000000000ULL, 0x3f98492528c90000ULL, 0xbd2aa0ba325a0c34ULL,
    0x3fef000000000000ULL, 0x3fa0415d89e74000ULL, 0x3d0111c05cf1d753ULL,
    0x3feec00000000000ULL, 0x3fa466aed42e0000ULL, 0xbd2c167375bdfd28ULL,
    0x3fee800000000000ULL, 0x3fa894aa149fc000ULL, 0xbd197995d05a267dULL,
    0x3fee400000000000ULL, 0x3faccb73cdddc000ULL, 0xbd1a68f247d82807ULL,
    0x3fee200000000000ULL, 0x3faeea31c006c000ULL, 0xbd0e113e4fc93b7bULL,
    0x3fede00000000000ULL, 0x3fb1973bd1466000ULL, 0xbd25325d560d9e9bULL,
    0x3feda00000000000ULL, 0x3fb3bdf5a7d1e000ULL, 0x3d2cc85ea5db4ed7ULL,
    0x3fed600000000000ULL, 0x3fb5e95a4d97a000ULL, 0xbd2c69063c5d1d1eULL,
    0x3fed400000000000ULL, 0x3fb700d30aeac000ULL, 0x3cec1e8da99ded32ULL,
    0x3fed000000000000ULL, 0x3fb9335e5d594000ULL, 0x3d23115c3abd47daULL,
    0x3fecc00000000000ULL, 0x3fbb6ac88dad6000ULL, 0xbd1390802bf768e5ULL,
    0x3feca00000000000ULL, 0x3fbc885801bc4000ULL, 0x3d2646d1c65aacd3ULL,
    0x3fec600000000000ULL, 0x3fbec739830a2000ULL, 0xbd2dc068afe645e0ULL,
    0x3fec400000000000ULL, 0x3fbfe89139dbe000ULL, 0xbd2534d64fa10afdULL,
    0x3fec000000000000ULL, 0x3fc1178e8227e000ULL, 0x3d21ef78ce2d07f2ULL,
    0x3febe00000000000ULL, 0x3fc1aa2b7e23f000ULL, 0x3d2ca78e44389934ULL,
    0x3feba00000000000ULL, 0x3fc2d1610c868000ULL, 0x3d039d6ccb81b4a1ULL,
    0x3feb800000000000ULL, 0x3fc365fcb0159000ULL, 0x3cc62fa8234b7289ULL,
    0x3feb400000000000ULL, 0x3fc4913d8333b000ULL, 0x3d25837954fdb678ULL,
    0x3feb200000000000ULL, 0x3fc527e5e4a1b000ULL, 0x3d2633e8e5697dc7ULL,
    0x3feae00000000000ULL, 0x3fc6574ebe8c1000ULL, 0x3d19cf8b2c3c2e78ULL,
    0x3feac00000000000ULL, 0x3fc6f0128b757000ULL, 0xbd25118de59c21e1ULL,
    0x3feaa00000000000ULL, 0x3fc7898d85445000ULL, 0xbd1c661070914305ULL,
    0x3fea600000000000ULL, 0x3fc8beafeb390000ULL, 0xbd073d54aae92cd1ULL,
    0x3fea400000000000ULL, 0x3fc95a5adcf70000ULL, 0x3d07f22858a0ff6fULL,
    0x3fea000000000000ULL, 0x3fca93ed3c8ae000ULL, 0xbd28724350562169ULL,
    0x3fe9e00000000000ULL, 0x3fcb31d8575bd000ULL, 0xbd0c358d4eace1aaULL,
    0x3fe9c00000000000ULL, 0x3fcbd087383be000ULL, 0xbd2d4bc4595412b6ULL,
    0x3fe9a00000000000ULL, 0x3fcc6ffbc6f01000ULL, 0xbcf1ec72c5962bd2ULL,
    0x3fe9600000000000ULL, 0x3fcdb13db0d49000ULL, 0xbd2aff2af715b035ULL,
    0x3fe9400000000000ULL, 0x3fce530effe71000ULL, 0x3cc212276041f430ULL,
    0x3fe9200000000000ULL, 0x3fcef5ade4dd0000ULL, 0xbcca211565bb8e11ULL,
    0x3fe9000000000000ULL, 0x3fcf991c6cb3b000ULL, 0x3d1bcbecca0cdf30ULL,
    0x3fe8c00000000000ULL, 0x3fd07138604d5800ULL, 0x3cf89cdb16ed4e91ULL,
    0x3fe8a00000000000ULL, 0x3fd0c42d67616000ULL, 0x3d27188b163ceae9ULL,
    0x3fe8800000000000ULL, 0x3fd1178e8227e800ULL, 0xbd2c210e63a5f01cULL,
    0x3fe8600000000000ULL, 0x3fd16b5ccbacf800ULL, 0x3d2b9acdf7a51681ULL,
    0x3fe8400000000000ULL, 0x3fd1bf99635a6800ULL, 0x3d2ca6ed5147bdb7ULL,
    0x3fe8200000000000ULL, 0x3fd214456d0eb800ULL, 0x3d0a87deba46baeaULL,
    0x3fe7e00000000000ULL, 0x3fd2bef07cdc9000ULL, 0x3d2a9cfa4a5004f4ULL,
    0x3fe7c00000000000ULL, 0x3fd314f1e1d36000ULL, 0xbd28e27ad3213cb8ULL,
    0x3fe7a00000000000ULL, 0x3fd36b6776be1000ULL, 0x3d116ecdb0f177c8ULL,
    0x3fe7800000000000ULL, 0x3fd3c25277333000ULL, 0x3d183b54b606bd5cULL,
    0x3fe7600000000000ULL, 0x3fd419b423d5e800ULL, 0x3d08e436ec90e09dULL,
    0x3fe7400000000000ULL, 0x3fd4718dc271c800ULL, 0xbd2f27ce0967d675ULL,
    0x3fe7200000000000ULL, 0x3fd4c9e09e173000ULL, 0xbd2e20891b0ad8a4ULL,
    0x3fe7000000000000ULL, 0x3fd522ae0738a000ULL, 0x3d2ebe708164c759ULL,
    0x3fe6e00000000000ULL, 0x3fd57bf753c8d000ULL, 0x3d1fadedee5d40efULL,
    0x3fe6c00000000000ULL, 0x3fd5d5bddf596000ULL, 0xbd0a0b2a08a465dcULL,
};
GL_TABLE unsigned long long gl_log_tab[256] = {
    0x3ff734f0c3e0de9fULL, 0xbfd7cc7f79e69000ULL, 0x3ff713786a2ce91fULL, 0xbfd76feec20d0000ULL,
    0x3ff6f26008fab5a0ULL, 0xbfd713e31351e000ULL, 0x3ff6d1a61f138c7dULL, 0xbfd6b85b38287800ULL,
    0x3ff6b1490bc5b4d1ULL, 0xbfd65d5590807800ULL, 0x3ff69147332f0cbaULL, 0xbfd602d076180000ULL,
    0x3ff6719f18224223ULL, 0xbfd5a8ca86909000ULL, 0x3ff6524f99a51ed9ULL, 0xbfd54f4356035000ULL,
    0x3ff63356aa8f24c4ULL, 0xbfd4f637c36b4000ULL, 0x3ff614b36b9ddc14ULL, 0xbfd49da7fda85000ULL,
    0x3ff5f66452c65c4cULL, 0xbfd445923989a800ULL, 0x3ff5d867b5912c4fULL, 0xbfd3edf439b0b800ULL,
    0x3ff5babccb5b90deULL, 0xbfd396ce448f7000ULL, 0x3ff59d61f2d91a78ULL, 0xbfd3401e17bda000ULL,
    0x3ff5805612465687ULL, 0xbfd2e9e2ef468000ULL, 0x3ff56397cee76bd3ULL, 0xbfd2941b3830e000ULL,
    0x3ff54725e2a77f93ULL, 0xbfd23ec58cda8800ULL, 0x3ff52aff42064583ULL, 0xbfd1e9e129279000ULL,
    0x3ff50f22dbb2bddfULL, 0xbfd1956d2b48f800ULL, 0x3ff4f38f4734ded7ULL, 0xbfd141679ab9f800ULL,
    0x3ff4d843cfde2840ULL, 0xbfd0edd094ef9800ULL, 0x3ff4bd3ec078a3c8ULL, 0xbfd09aa518db1000ULL,
    0x3ff4a27fc3e0258aULL, 0xbfd047e65263b800ULL, 0x3ff4880524d48434ULL, 0xbfcfeb224586f000ULL,
    0x3ff46dce1b192d0bULL, 0xbfcf474a7517b000ULL, 0x3ff453d9d3391854ULL, 0xbfcea4443d103000ULL,
    0x3ff43a2744b4845aULL, 0xbfce020d44e9b000ULL, 0x3ff420b54115f8fbULL, 0xbfcd60a22977f000ULL,
    0x3ff40782da3ef4b1ULL, 0xbfccc00104959000ULL, 0x3ff3ee8f5d57fe8fULL, 0xbfcc202956891000ULL,
    0x3ff3d5d9a00b4ce9ULL, 0xbfcb81178d811000ULL, 0x3ff3bd60c010c12bULL, 0xbfcae2c9ccd3d000ULL,
    0x3ff3a5242b75dab8ULL, 0xbfca45402e129000ULL, 0x3ff38d22cd9fd002ULL, 0xbfc9a877681df000ULL,
    0x3ff3755bc5847a1cULL, 0xbfc90c6d69483000ULL, 0x3ff35dce49ad36e2ULL, 0xbfc87120a645c000ULL,
    0x3ff34679984dd440ULL, 0xbfc7d68fb4143000ULL, 0x3ff32f5cceffcb24ULL, 0xbfc73cb83c627000ULL,
    0x3ff3187775a10d49ULL, 0xbfc6a39a9b376000ULL, 0x3ff301c8373e3990ULL, 0xbfc60b3154b7a000ULL,
    0x3ff2eb4ebb95f841ULL, 0xbfc5737d76243000ULL, 0x3ff2d50a0219a9d1ULL, 0xbfc4dc7b8fc23000ULL,
    0x3ff2bef9a8b7fd2aULL, 0xbfc4462c51d20000ULL, 0x3ff2a91c7a0c1babULL, 0xbfc3b08abc830000ULL,
    0x3ff293726014b530ULL, 0xbfc31b996b490000ULL, 0x3ff27dfa5757a1f5ULL, 0xbfc2875490a44000ULL,
    0x3ff268b39b1d3bbfULL, 0xbfc1f3b9f879a000ULL, 0x3ff2539d838ff5bdULL, 0xbfc160c8252ca000ULL,
    0x3ff23eb7aac9083bULL, 0xbfc0ce7f57f72000ULL, 0x3ff22a012ba940b6ULL, 0xbfc03cdc49fea000ULL,
    0x3ff2157996cc4132ULL, 0xbfbf57bdbc4b8000ULL, 0x3ff201201dd2fc9bULL, 0xbfbe370896404000ULL,
    0x3ff1ecf4494d480bULL, 0xbfbd17983ef94000ULL, 0x3ff1d8f5528f6569ULL, 0xbfbbf9674ed8a000ULL,
    0x3ff1c52311577e7cULL, 0xbfbadc79202f6000ULL, 0x3ff1b17c74cb26e9ULL, 0xbfb9c0c3e7288000ULL,
    0x3ff19e010c2c1ab6ULL, 0xbfb8a646b372c000ULL, 0x3ff18ab07bb670bdULL, 0xbfb78d01b3ac0000ULL,
    0x3ff1778a25efbcb6ULL, 0xbfb674f145380000ULL, 0x3ff1648d354c31daULL, 0xbfb55e0e6d878000ULL,
    0x3ff151b990275fddULL, 0xbfb4485cdea1e000ULL, 0x3ff13f0ea432d24cULL, 0xbfb333d94d6aa000ULL,
    0x3ff12c8b7210f9daULL, 0xbfb22079f8c56000ULL, 0x3ff11a3028ecb531ULL, 0xbfb10e4698622000ULL,
    0x3ff107fbda8434afULL, 0xbfaffa6c6ad20000ULL, 0x3ff0f5ee0f4e6bb3ULL, 0xbfadda8d4a774000ULL,
    0x3ff0e4065d2a9fceULL, 0xbfabbcece4850000ULL, 0x3ff0d244632ca521ULL, 0xbfa9a1894012c000ULL,
    0x3ff0c0a77ce2981aULL, 0xbfa788583302c000ULL, 0x3ff0af2f83c636d1ULL, 0xbfa5715e67d68000ULL,
    0x3ff09ddb98a01339ULL, 0xbfa35c8a49658000ULL, 0x3ff08cabaf52e7dfULL, 0xbfa149e364154000ULL,
    0x3ff07b9f2f4e28fbULL, 0xbf9e72c082eb8000ULL, 0x3ff06ab58c358f19ULL, 0xbf9a55f152528000ULL,
    0x3ff059eea5ecf92cULL, 0xbf963d62cf818000ULL, 0x3ff04949cdd12c90ULL, 0xbf9228fb8caa0000ULL,
    0x3ff038c6c6f0ada9ULL, 0xbf8c317b20f90000ULL, 0x3ff02865137932a9ULL, 0xbf8419355daa0000ULL,
    0x3ff0182427ea7348ULL, 0xbf781203c2ec0000ULL, 0x3ff008040614b195ULL, 0xbf60040979240000ULL,
    0x3fefe01ff726fa1aULL, 0x3f6feff384900000ULL, 0x3fefa11cc261ea74ULL, 0x3f87dc41353d0000ULL,
    0x3fef6310b081992eULL, 0x3f93cea3c4c28000ULL, 0x3fef25f63ceeadcdULL, 0x3f9b9fc114890000ULL,
    0x3feee9c8039113e7ULL, 0x3fa1b0d8ce110000ULL, 0x3feeae8078cbb1abULL, 0x3fa58a5bd001c000ULL,
    0x3fee741aa29d0c9bULL, 0x3fa95c8340d88000ULL, 0x3fee3a91830a99b5ULL, 0x3fad276aef578000ULL,
    0x3fee01e009609a56ULL, 0x3fb07598e598c000ULL, 0x3fedca01e577bb98ULL, 0x3fb253f5e30d2000ULL,
    0x3fed92f20b7c9103ULL, 0x3fb42edd8b380000ULL, 0x3fed5cac66fb5cceULL, 0x3fb606598757c000ULL,
    0x3fed272caa5ede9dULL, 0x3fb7da76356a0000ULL, 0x3fecf26e3e6b2ccdULL, 0x3fb9ab434e1c6000ULL,
    0x3fecbe6da2a77902ULL, 0x3fbb78c7bb0d6000ULL, 0x3fec8b266d37086dULL, 0x3fbd431332e72000ULL,
    0x3fec5894bd5d5804ULL, 0x3fbf0a3171de6000ULL, 0x3fec26b533bb9f8cULL, 0x3fc067152b914000ULL,
    0x3febf583eeece73fULL, 0x3fc147858292b000ULL, 0x3febc4fd75db96c1ULL, 0x3fc2266ecdca3000ULL,
    0x3feb951e0c864a28ULL, 0x3fc303d7a6c55000ULL, 0x3feb65e2c5ef3e2cULL, 0x3fc3dfc33c331000ULL,
    0x3feb374867c9888bULL, 0x3fc4ba366b7a8000ULL, 0x3feb094b211d304aULL, 0x3fc5933928d1f000ULL,
    0x3feadbe885f2ef7eULL, 0x3fc66acd2418f000ULL, 0x3feaaf1d31603da2ULL, 0x3fc740f8ec669000ULL,
    0x3fea82e63fd358a7ULL, 0x3fc815c0f51af000ULL, 0x3fea5740ef09738bULL, 0x3fc8e92954f68000ULL,
    0x3fea2c2a90ab4b27ULL, 0x3fc9bb3602f84000ULL, 0x3fea01a01393f2d1ULL, 0x3fca8bed1c2c0000ULL,
    0x3fe9d79f24db3c1bULL, 0x3fcb5b515c01d000ULL, 0x3fe9ae2505c7b190ULL, 0x3fcc2967ccbcc000ULL,
    0x3fe9852ef297ce2fULL, 0x3fccf635d5486000ULL, 0x3fe95cbaeea44b75ULL, 0x3fcdc1bd3446c000ULL,
    0x3fe934c69de74838ULL, 0x3fce8c01b8cfe000ULL, 0x3fe90d4f2f6752e6ULL, 0x3fcf5509c0179000ULL,
    0x3fe8e6528effd79dULL, 0x3fd00e6c121fb800ULL, 0x3fe8bfce9fcc007cULL, 0x3fd071b80e93d000ULL,
    0x3fe899c0dabec30eULL, 0x3fd0d46b9e867000ULL, 0x3fe87427aa2317fbULL, 0x3fd13687334bd000ULL,
    0x3fe84f00acb39a08ULL, 0x3fd1980d67234800ULL, 0x3fe82a49e8653e55ULL, 0x3fd1f8ffe0cc8000ULL,
    0x3fe8060195f40260ULL, 0x3fd2595fd7636800ULL, 0x3fe7e22563e0a329ULL, 0x3fd2b9300914a800ULL,
    0x3fe7beb377dcb5adULL, 0x3fd3187210436000ULL, 0x3fe79baa679725c2ULL, 0x3fd377266dec1800ULL,
    0x3fe77907f2170657ULL, 0x3fd3d54ffbaf3000ULL, 0x3fe756cadbd6130cULL, 0x3fd432eee32fe000ULL,
};
GL_TABLE unsigned long long gl_exp2f_tab[32] = {
    0x3ff0000000000000ULL, 0x3fefd9b0d3158574ULL, 0x3fefb5586cf9890fULL, 0x3fef9301d0125b51ULL,
    0x3fef72b83c7d517bULL, 0x3fef54873168b9aaULL, 0x3fef387a6e756238ULL, 0x3fef1e9df51fdee1ULL,
    0x3fef06fe0a31b715ULL, 0x3feef1a7373aa9cbULL, 0x3feedea64c123422ULL, 0x3feece086061892dULL,
    0x3feebfdad5362a27ULL, 0x3feeb42b569d4f82ULL, 0x3feeab07dd485429ULL, 0x3feea47eb03a5585ULL,
    0x3feea09e667f3bcdULL, 0x3fee9f75e8ec5f74ULL, 0x3feea11473eb0187ULL, 0x3feea589994cce13ULL,
    0x3feeace5422aa0dbULL, 0x3feeb737b0cdc5e5ULL, 0x3feec49182a3f090ULL, 0x3feed503b23e255dULL,
    0x3feee89f995ad3adULL, 0x3feeff76f2fb5e47ULL, 0x3fef199bdd85529cULL, 0x3fef3720dcef9069ULL,
    0x3fef5818dcfba487ULL, 0x3fef7c97337b9b5fULL, 0x3fefa4afa2a490daULL, 0x3fefd0765b6e4540ULL,
};
GL_TABLE unsigned long long gl_powf_tab[32] = {
    0x3ff661ec79f8f3beULL, 0xbfdefec65b963019ULL, 0x3ff571ed4aaf883dULL, 0xbfdb0b6832d4fca4ULL,
    0x3ff49539f0f010b0ULL, 0xbfd7418b0a1fb77bULL, 0x3ff3c995b0b80385ULL, 0xbfd39de91a6dcf7bULL,
    0x3ff30d190c8864a5ULL, 0xbfd01d9bf3f2b631ULL, 0x3ff25e227b0b8ea0ULL, 0xbfc97c1d1b3b7af0ULL,
    0x3ff1bb4a4a1a343fULL, 0xbfc2f9e393af3c9fULL, 0x3ff12358f08ae5baULL, 0xbfb960cbbf788d5cULL,
    0x3ff0953f419900a7ULL, 0xbfaa6f9db6475fceULL, 0x3ff0000000000000ULL, 0x0000000000000000ULL,
    0x3fee608cfd9a47acULL, 0x3fb338ca9f24f53dULL, 0x3feca4b31f026aa0ULL, 0x3fc476a9543891baULL,
    0x3feb2036576afce6ULL, 0x3fce840b4ac4e4d2ULL, 0x3fe9c2d163a1aa2dULL, 0x3fd40645f0c6651cULL,
    0x3fe886e6037841edULL, 0x3fd88e9c2c1b9ff8ULL, 0x3fe767dcf5534862ULL, 0x3fdce0a44eb17bccULL,
};
GL_TABLE unsigned long long gl_logf_tab[32] = {
    0x3ff661ec79f8f3beULL, 0xbfd57bf7808caadeULL, 0x3ff571ed4aaf883dULL, 0xbfd2bef0a7c06ddbULL,
    0x3ff49539f0f010b0ULL, 0xbfd01eae7f513a67ULL, 0x3ff3c995b0b80385ULL, 0xbfcb31d8a68224e9ULL,
    0x3ff30d190c8864a5ULL, 0xbfc6574f0ac07758ULL, 0x3ff25e227b0b8ea0ULL, 0xbfc1aa2bc79c8100ULL,
    0x3ff1bb4a4a1a343fULL, 0xbfba4e76ce8c0e5eULL, 0x3ff12358f08ae5baULL, 0xbfb1973c5a611cccULL,
    0x3ff0953f419900a7ULL, 0xbfa252f438e10c1eULL, 0x3ff0000000000000ULL, 0x0000000000000000ULL,
    0x3fee608cfd9a47acULL, 0x3faaa5aa5df25984ULL, 0x3feca4b31f026aa0ULL, 0x3fbc5e53aa362eb4ULL,
    0x3feb2036576afce6ULL, 0x3fc526e57720db08ULL, 0x3fe9c2d163a1aa2dULL, 0x3fcbc2860d224770ULL,
    0x3fe886e6037841edULL, 0x3fd1058bc8a07ee1ULL, 0x3fe767dcf5534862ULL, 0x3fd4043057b6ee09ULL,
};

GL_FN double gl_exp_tail(double x, double xtail, int hastail) {
    unsigned abstop = (unsigned)(gl_u(x) >> 52) & 0x7ffu;
    int special = 0;
    if (abstop - 0x3c9u >= 0x408u - 0x3c9u) {
        if (abstop - 0x3c9u >= 0x80000000u) return 1.0 + x;
        if (abstop >= 0x409u) return (gl_u(x) >> 63) ? 0.0 : gl_d(0x7ff0000000000000ULL);
        special = 1;
    }
    const double shift = gl_d(0x4338000000000000ULL);
    double kd = GL_FMA(gl_d(0x40671547652b82feULL), x, shift);
    unsigned long long ki = gl_u(kd);
    kd = kd - shift;
    double r = GL_FMA(kd, gl_d(0xbd0cf79abc9e3b3aULL), GL_FMA(kd, gl_d(0xbf762e42fefa0000ULL), x));
    if (hastail) r = r + xtail;
    unsigned idx = 2u * (unsigned)(ki % 128ULL);
    unsigned long long sbits = gl_exp_tab[idx + 1] + (ki << 45);
    double tail = gl_d(gl_exp_tab[idx]);
    double r2 = r * r;
    double tmp = GL_FMA(r2, GL_FMA(r, gl_d(0x3fc555555555543cULL), gl_d(0x3fdffffffffffdbdULL)), tail + r);
    tmp = GL_FMA(r2 * r2, GL_FMA(r, gl_d(0x3f81111167a4d017ULL), gl_d(0x3fa55555cf172b91ULL)), tmp);
    if (special) {
        if ((ki & 0x80000000ULL) == 0) {
            double scale = gl_d(sbits - (1009ULL << 52));
            return gl_d(0x7f00000000000000ULL) * GL_FMA(scale, tmp, scale);
        }
        double scale = gl_d(sbits + (1022ULL << 52));
        // glibc's build does not fuse here: the product is used again in the next block
        double y = scale + scale * tmp;
        if (y < 1.0) {
            double lo = scale - y + scale * tmp;
            double hi = 1.0 + y;
            lo = 1.0 - hi + y + lo;
            y = (hi + lo) - 1.0;
            if (y == 0.0) y = 0.0;
        }
        return gl_d(0x0010000000000000ULL) * y;
    }
    double scale = gl_d(sbits);
    return GL_FMA(scale, tmp, scale);
}
GL_FN double gl_exp(double x) { return gl_exp_tail(x, 0.0, 0); }

GL_FN double gl_log(double x) {
    unsigned long long ix = gl_u(x);
    if (ix - 0x3fee000000000000ULL < 0x3ff1090000000000ULL - 0x3fee000000000000ULL) {
        if (ix == 0x3ff0000000000000ULL) return 0.0;
        double r = x - 1.0, r2 = r * r, r3 = r * r2;
        double c = GL_FMA(r3, gl_d(0xbfb5521375d145cdULL), GL_FMA(r2, gl_d(0x3fb78182f7afd085ULL), GL_FMA(r, gl_d(0xbfb999eb43b068ffULL), gl_d(0x3fbc7184282ad6caULL))));
        double b = GL_FMA(r3, c, GL_FMA(r2, gl_d(0xbfbfffffa4423d65ULL), GL_FMA(r, gl_d(0x3fc24924a344de30ULL), gl_d(0xbfc55555556745a7ULL))));
        double a = GL_FMA(r3, b, GL_FMA(r2, gl_d(0x3fc999999995dd0cULL), GL_FMA(r, gl_d(0xbfcffffffffffdcbULL), gl_d(0x3fd5555555555577ULL))));
        double w = r * gl_d(0x41a0000000000000ULL);
        double rhi = r + w - w, rlo = r - rhi;
        w = rhi * rhi * gl_d(0xbfe0000000000000ULL);
        double hi = r + w, lo = r - hi + w;
        lo = GL_FMA(gl_d(0xbfe0000000000000ULL) * rlo, rhi + r, lo);
        double y = GL_FMA(r3, a, lo);
        return y + hi;
    }
    unsigned long long tmp = ix - 0x3fe6000000000000ULL;
    int i = (int)((tmp >> 45) % 128ULL);
    int k = (int)((long long)tmp >> 52);
    double z = gl_d(ix - (tmp & (0xfffULL << 52)));
    double r = GL_FMA(z, gl_d(gl_log_tab[2 * i]), -1.0);
    double kd = (double)k;
    double w = GL_FMA(kd, gl_d(0x3fe62e42fefa3800ULL), gl_d(gl_log_tab[2 * i + 1]));
    double hi = w + r;
    double lo = GL_FMA(kd, gl_d(0x3d2ef35793c76730ULL), w - hi + r);
    double r2 = r * r;
    double q = GL_FMA(r2, GL_FMA(r, gl_d(0xbfc55575e506c89fULL), gl_d(0x3fc999b324f10111ULL)), GL_FMA(r, gl_d(0xbfcfffffffeb4590ULL), gl_d(0x3fd555555551305bULL)));
    return GL_FMA(r * r2, q, GL_FMA(r2, gl_d(0xbfe0000000000001ULL), lo)) + hi;
}

GL_FN double gl_pow(double x, double y) {
    unsigned long long ix = gl_u(x);
    if (x == 0.0) return 0.0;
    if (y == 0.0) return 1.0;
    unsigned long long tmp = ix - 0x3fe6955500000000ULL;
    int i = (int)((tmp >> 45) % 128ULL);
    int k = (int)((long long)tmp >> 52);
    double z = gl_d(ix - (tmp & (0xfffULL << 52)));
    double kd = (double)k;
    double r = GL_FMA(z, gl_d(gl_pow_tab[3 * i]), -1.0);
    double t1 = GL_FMA(kd, gl_d(0x3fe62e42fefa3800ULL), gl_d(gl_pow_tab[3 * i + 1]));
    double t2 = t1 + r;
    double lo1 = GL_FMA(kd, gl_d(0x3d2ef35793c76730ULL), gl_d(gl_pow_tab[3 * i + 2]));
    double lo2 = t1 - t2 + r;
    double ar = gl_d(0xbfe0000000000000ULL) * r, ar2 = r * ar, ar3 = r * ar2;
    double hi = t2 + ar2;
    double lo3 = GL_FMA(ar, r, -ar2);
    double lo4 = t2 - hi + ar2;
    double p = GL_FMA(ar2, GL_FMA(r, gl_d(0x3ff0002b8b263fc3ULL), gl_d(0xbff2495b9b4845e9ULL)), GL_FMA(r, gl_d(0xbfe555555529a47aULL), gl_d(0x3fe999999959554eULL)));
    p = GL_FMA(ar2, p, GL_FMA(r, gl_d(0x3fe0000000000006ULL), gl_d(0xbfe5555555555560ULL)));
    double lo = GL_FMA(ar3, p, lo1 + lo2 + lo3 + lo4);
    double head = hi + lo;
    double tail = hi - head + lo;
    double ehi = y * head;
    double elo = GL_FMA(y, tail, GL_FMA(y, head, -ehi));
    return gl_exp_tail(ehi, elo, 1);
}

GL_FN float gl_powf(float x, float y) {
    if (y == 0.0f || x == 1.0f) return 1.0f;
    unsigned ix = gl_uf(x), tmp = ix - 0x3f330000u;
    int i = (int)((tmp >> 19) % 16u);
    unsigned top = tmp & 0xff800000u;
    int k = (int)top >> 23;
    double z = (double)gl_f(ix - top);
    double r = GL_FMA(z, gl_d(gl_powf_tab[2 * i]), -1.0);
    double y0 = gl_d(gl_powf_tab[2 * i + 1]) + (double)k;
    double r2 = r * r;
    double a = GL_FMA(gl_d(0x3fd27616c9496e0bULL), r, gl_d(0xbfd71969a075c67aULL));
    double p = GL_FMA(gl_d(0x3fdec70a6ca7baddULL), r, gl_d(0xbfe7154748bef6c8ULL));
    double r4 = r2 * r2;
    double q = GL_FMA(gl_d(0x3ff71547652ab82bULL), r, y0);
    q = GL_FMA(p, r2, q);
    a = GL_FMA(a, r4, q);
    double xd = (double)y * a;
    const double shift = gl_d(0x42e8000000000000ULL);
    double kd = xd + shift;
    unsigned long long ki = gl_u(kd);
    kd = kd - shift;
    r = xd - kd;
    double s = gl_d(gl_exp2f_tab[ki % 32ULL] + (ki << 47));
    z = GL_FMA(gl_d(0x3fac6af84b912394ULL), r, gl_d(0x3fcebfce50fac4f3ULL));
    r2 = r * r;
    double v = GL_FMA(gl_d(0x3fe62e42ff0c52d6ULL), r, 1.0);
    v = GL_FMA(z, r2, v);
    return (float)(v * s);
}

GL_FN float gl_expf(float x) {
    const double scale = gl_d(0x40471547652b82feULL);
    const double shift = gl_d(0x4338000000000000ULL);
    double kd = GL_FMA(scale, (double)x, shift);
    unsigned long long ki = gl_u(kd);
    kd = kd - shift;
    double r = GL_FMA(scale, (double)x, -kd);
    double s = gl_d(gl_exp2f_tab[ki % 32ULL] + (ki << 47));
    double z = GL_FMA(gl_d(0x3ebc6af84b912394ULL), r, gl_d(0x3f2ebfce50fac4f3ULL));
    double r2 = r * r;
    double y = GL_FMA(gl_d(0x3f962e42ff0c52d6ULL), r, 1.0);
    y = GL_FMA(z, r2, y);
    return (float)(y * s);
}

GL_FN float gl_logf(float x) {
    unsigned ix = gl_uf(x);
    if (ix == 0x3f800000u) return 0.0f;
    unsigned tmp = ix - 0x3f330000u;
    int i = (int)((tmp >> 19) % 16u);
    int k = (int)tmp >> 23;
    double z = (double)gl_f(ix - (tmp & 0xff800000u));
    double r = GL_FMA(z, gl_d(gl_logf_tab[2 * i]), -1.0);
    double y0 = GL_FMA((double)k, gl_d(0x3fe62e42fefa39efULL), gl_d(gl_logf_tab[2 * i + 1]));
    double r2 = r * r;
    double y = GL_FMA(gl_d(0x3fd5575b0be00b6aULL), r, gl_d(0xbfdffffef20a4123ULL));
    y = GL_FMA(gl_d(0xbfd00ea348b88334ULL), r2, y);
    return (float)GL_FMA(y, r2, y0 + r);
}
#endif
